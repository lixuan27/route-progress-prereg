#!/usr/bin/env python3
"""Fill the placeholders of prereg/PREREG_v1.1.md and write prereg/PREREG_v1.1.filled.md, the document
that prereg/freeze.py hashes into prereg/FREEZE_SHA256SUMS_v1.1. Modelled on the frozen
prereg/fill_prereg.py (v1.0), which is not changed. Standard library only, Python >= 3.9.

    /usr/bin/python3 -I prereg/fill_prereg_v11.py            # fill; exit 1 and write nothing if refused
    /usr/bin/python3 -I prereg/fill_prereg_v11.py --list     # print every placeholder of the template
    /usr/bin/python3 -I prereg/fill_prereg_v11.py --check    # the filled file on disk is the current fill

Two kinds of placeholder, both spelled {{NAME}} with NAME in [A-Za-z0-9_] (the only spelling the frozen
prereg/freeze.py recognises when it checks that the filled file is an instance of the template; a
placeholder with a colon, such as "{{OPSMOKE:name}}", could never be frozen, so the OP-smoke placeholders
are spelled {{OPSMOKE_name}}):

  {{SHA_...}}       the sha256 of one file of FILES, computed here from the file itself.
  {{OPSMOKE_...}}   one number or word of the combined O+P GPU smoke. These are typed by hand, from
                    ops/v11/OP_SMOKE_RUNBOOK.md, into prereg/v11_opsmoke_values.json, which this script
                    reads. Nothing is guessed: a missing, null or empty value refuses the fill.

The fill is refused (exit 1, the filled file is not written or touched) when
  1. the template holds a '{{' that is not a known {{SHA_...}} or {{OPSMOKE_...}} key (a colon form included);
  2. a file of FILES does not exist;
  3. the values file is missing or not of the expected shape; a template OPSMOKE key has no value; the
     file has a value the template does not use; a value is not a non-empty string of at most 80
     characters without '{', '}', '|', a backquote or a line break; a final (not dry-run) value is a
     stand-in word instead of a result (TBD, TODO, null, none, n/a, pending, unknown, dummy..., a key
     name, or punctuation only). A quantity that the smoke did not produce is written "not measured" or
     "not run", which the document's text provides for;
  4. the values file says "dry_run": true and --allow-dry-run-values is not given (dummy values are for
     a dry run on a temporary COPY of the tree only);
  5. the values file's "source.runbook_sha256" is not the sha256 of ops/v11/OP_SMOKE_RUNBOOK.md as it is
     now (the values must be read from the final runbook; skipped for dry-run values);
  6. prereg/freeze_manifest_v1.1.txt does not list exactly the files of FILES plus the filled document;
  7. a line of the two node-side listings rl/SHA256SUMS.rl and cluster/sbatch/rp_g0_SHA256SUMS does not
     match the file it names (prereg/freeze.py does not verify them: their names are not SHA256SUMS). A
     line of rl/SHA256SUMS.rl names a file of rl/ or, for the recipe copies of the cluster layout, the
     file of that name in s0/rl_recipe/ (eight pinned by v1.0, gpu_memory_plan.csv a file of FILES);
  8. a placeholder is left after filling, or the result is not an instance of the template under the
     frozen prereg/freeze.py's own check (match_template);
  9. for final (not dry-run) values: ops/g0/g0_plan.json does not evaluate the gate run's step 0 as section
     4.1 of the template says (one GPU evaluation job of the gate run, in the gate wave, that evaluates step 0
     and nothing else, whose dependencies never wait for the END of the gate's RL job, and no other GPU
     evaluation of that run that includes step 0). With dry-run values the problems are printed as a warning
     and the fill goes on (a dry run exercises the mechanics on a copy, not the plan).

Freeze procedure (the Status section of the template): fill, then `--check` (exit 0), then the frozen
prereg/freeze.py with its four v1.1 arguments (--dry-run first), then both `freeze.py --check`. The
`--check` of this script is the only check that the OP-smoke numbers of the filled document are those
of the values file: prereg/freeze.py accepts any text in their place. It is valid at the freeze only,
because it depends on the runbook, which is not frozen. `--allow-dry-run-values` is for temporary copies;
it is never used in the project tree.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys

ROOT_DEFAULT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATE = "prereg/PREREG_v1.1.md"
FILLED = "prereg/PREREG_v1.1.filled.md"
MANIFEST = "prereg/freeze_manifest_v1.1.txt"
VALUES = "prereg/v11_opsmoke_values.json"
RUNBOOK = "ops/v11/OP_SMOKE_RUNBOOK.md"
FREEZE = "prereg/freeze.py"
SELF = "prereg/fill_prereg_v11.py"

# Every file that v1.1 freezes, except the filled document (it cannot state its own hash). The order
# is the order of the table of section 1.
FILES = (
    # the preregistration v1.1 and its mechanics
    "prereg/PREREG_v1.1.md",
    "prereg/fill_prereg_v11.py",
    "prereg/v11_opsmoke_values.json",
    "prereg/freeze_manifest_v1.1.txt",
    "tests/test_freeze_v11.py",
    "tests/test_fill_prereg_v11.py",
    "prereg/publish_v11.py",
    "tests/test_publish_v11.py",
    # checkpoints and conversions
    "s0/data/checkpoint_sha256.txt",
    "s0/assets/bf16_conversions.json",
    # reading code
    "src/rp_readout.py",
    "src/rp_nll_ms.py",
    "src/rp_gnull.py",
    "src/rp_aggregate_g0.py",
    "src/rp_cert_decision.py",
    "cluster/rp_readout_job.sh",
    "s0/gnull/gnull_gsm8k_test.json",
    "s0/gnull/gnull_symbolic.json",
    "s0/gnull/SHA256SUMS",
    # verl integration of the RL recipe
    "rl/rp_trainer.py",
    "rl/rp_runlib.py",
    "rl/launch_rl.sh",
    "rl/rp_eval_hook.py",
    "rl/rp_preflight.py",
    "rl/rp_agent_loop_rt.py",
    "rl/config/rp_agent_loops_rt.yaml",
    "rl/SHA256SUMS.rl",
    # the one recipe copy of rl/SHA256SUMS.rl that no listing of v1.0 pins (final review F1)
    "s0/rl_recipe/gpu_memory_plan.csv",
    # registered job wrappers
    "cluster/sbatch/rp_g0_readout.sbatch",
    "cluster/sbatch/rp_g0_rl.sbatch",
    "cluster/sbatch/rp_eval_cpu.sbatch",
    "cluster/sbatch/rp_g0_SHA256SUMS",
    # G0 plan and orchestration
    "ops/g0/g0_plan.json",
    "cluster/rp_g0_submit.py",
    "cluster/rp_g0_monitor.py",
    "cluster/rp_deploy.sh",
    "cluster/rp_rl_e4_textcheck.py",
    # tests
    "tests/test_readout_pipeline.py",
    "tests/test_rl_integration.py",
    "tests/test_cert_decision.py",
    "tests/test_o_package.py",
    "tests/test_p_package.py",
    "tests/test_q_package.py",
)


def key_of(path):
    """Placeholder key of a file: SHA_ + the path in upper case with every other character as '_'."""
    return "SHA_" + re.sub(r"[^A-Za-z0-9]", "_", path).upper()


# {KEY: relative path}, the same shape as fill_prereg.HASHED of v1.0
HASHED = {key_of(p): p for p in FILES}

OPSMOKE_PREFIX = "OPSMOKE_"
_KEY = re.compile(r"\{\{([A-Za-z0-9_]+)\}\}")
_BAD_VALUE = re.compile(r"[{}|`\r\n]")
MAX_VALUE_LEN = 80
# Final values that are a stand-in for a result, compared after dropping everything but letters and digits
# and lower-casing ("<pending>" -> "pending", "N/A" -> "na"). "not measured" and "not run" are results.
STAND_IN_WORDS = frozenset(("tbd", "tba", "todo", "fixme", "null", "none", "nan", "na", "pending", "unknown",
                            "placeholder", "xxx", "value", "number"))
STAND_IN_PREFIXES = ("dummy", "opsmoke", "todo", "tbd")


def stand_in(value):
    """True if a final value is a stand-in word, a key name or punctuation only."""
    core = re.sub(r"[^a-z0-9]+", "", value.lower())
    return (not core) or core in STAND_IN_WORDS or core.startswith(STAND_IN_PREFIXES)


class Refused(Exception):
    pass


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def template_keys(text):
    """(hash keys, opsmoke keys) used by the template, each in order of first use. Refuses any '{{'
    that is not a known key."""
    keys = []
    for k in _KEY.findall(text):
        if k not in keys:
            keys.append(k)
    stripped = _KEY.sub("", text)
    if "{{" in stripped or "}}" in stripped:
        lines = [str(no) for no, line in enumerate(text.splitlines(), 1)
                 if "{{" in _KEY.sub("", line) or "}}" in _KEY.sub("", line)]
        raise Refused("the template holds '{{' or '}}' outside a {{NAME}} placeholder (NAME in "
                      "[A-Za-z0-9_]) on line(s) %s; prereg/freeze.py cannot check such a placeholder"
                      % ", ".join(lines[:20]))
    unknown = [k for k in keys if k not in HASHED and not k.startswith(OPSMOKE_PREFIX)]
    if unknown:
        raise Refused("unknown placeholder(s) in the template: %s" % ", ".join(unknown))
    if len(HASHED) != len(FILES):
        raise Refused("two files of FILES share a placeholder key")
    return [k for k in keys if k in HASHED], [k for k in keys if k.startswith(OPSMOKE_PREFIX)]


def read_values(root, values_rel, ops_keys, allow_dry_run):
    """The OP-smoke values {key: string}; raises Refused on anything that is not a complete, final file."""
    path = os.path.join(root, values_rel)
    if not os.path.isfile(path):
        raise Refused("%s does not exist: the OP-smoke numbers have not been typed in" % values_rel)
    try:
        doc = json.load(open(path, encoding="utf-8"))
    except ValueError as e:
        raise Refused("%s is not JSON: %s" % (values_rel, e))
    if not isinstance(doc, dict) or not isinstance(doc.get("values"), dict):
        raise Refused("%s: expected an object with a \"values\" object" % values_rel)
    vals, errors = doc["values"], []
    for k in ops_keys:
        v = vals.get(k)
        if v is None:
            errors.append("%s: no value (null or missing)" % k)
        elif not isinstance(v, str):
            errors.append("%s: the value must be a string as it is to appear in the document, got %s"
                          % (k, type(v).__name__))
        elif not v.strip() or v != v.strip():
            errors.append("%s: empty value, or a value with leading or trailing blanks" % k)
        elif len(v) > MAX_VALUE_LEN or _BAD_VALUE.search(v):
            errors.append("%s: at most %d characters and none of { } | ` or a line break" % (k, MAX_VALUE_LEN))
    for k in sorted(vals):
        if k not in ops_keys:
            errors.append("%s: in the values file but not a placeholder of the template" % k)
    dry = doc.get("dry_run")
    if dry not in (True, False):
        errors.append("\"dry_run\" must be true or false")
    elif dry and not allow_dry_run:
        errors.append("the values are marked \"dry_run\": true (dummy values); a real fill needs the "
                      "numbers of %s and \"dry_run\": false" % RUNBOOK)
    elif not dry:
        for k in ops_keys:
            if isinstance(vals.get(k), str) and vals[k].strip() and stand_in(vals[k]):
                errors.append("%s: %r is a stand-in, not a result (write the number or word of the runbook, "
                              "or \"not measured\" / \"not run\")" % (k, vals[k]))
        src = doc.get("source") if isinstance(doc.get("source"), dict) else {}
        rb = os.path.join(root, RUNBOOK)
        if not os.path.isfile(rb):
            errors.append("%s does not exist" % RUNBOOK)
        elif src.get("runbook_sha256") != sha256_file(rb):
            errors.append("\"source.runbook_sha256\" is %r but %s is now %s: read the values again from "
                          "the final runbook and record its sha256"
                          % (src.get("runbook_sha256"), RUNBOOK, sha256_file(rb)))
        for field in ("filled_by", "filled_at"):
            if not (isinstance(src.get(field), str) and src[field].strip()):
                errors.append("\"source.%s\" is missing" % field)
    if errors:
        raise Refused("%s:\n  " % values_rel + "\n  ".join(errors))
    return {k: vals[k] for k in ops_keys}, bool(dry)


def manifest_paths(root):
    path = os.path.join(root, MANIFEST)
    if not os.path.isfile(path):
        raise Refused("%s does not exist" % MANIFEST)
    out = []
    for line in open(path, encoding="utf-8").read().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        out.append(re.split(r"\s+#", s, maxsplit=1)[0].strip())
    return out


# Listings in the cluster's layout that freeze.py does not treat as nested: {listing: directories, relative to
# the root, in which a named path is looked up (first hit counts; for the recipe copies the base name is used)}.
NODE_LISTINGS = {
    "rl/SHA256SUMS.rl": ("rl", "s0/rl_recipe"),
    "cluster/sbatch/rp_g0_SHA256SUMS": ("",),
}
_SUMLINE = re.compile(r"^([0-9a-f]{64}) [ *](.+)$")


def check_node_listings(root, listings=None):
    """Every line of the node-side listings that FILES holds must match the file it names. Returns the number
    of lines verified; raises Refused."""
    errors, n = [], 0
    for rel, bases in sorted((NODE_LISTINGS if listings is None else listings).items()):
        if rel not in FILES:
            continue
        lines = [x for x in open(os.path.join(root, rel), encoding="utf-8").read().splitlines() if x.strip()]
        if not lines:
            errors.append("%s lists no file" % rel)
        for no, line in enumerate(lines, 1):
            m = _SUMLINE.match(line)
            if not m or m.group(2).startswith("/") or ".." in m.group(2).split("/"):
                errors.append("%s line %d: malformed" % (rel, no))
                continue
            hx, name = m.groups()
            cands = [os.path.join(root, bases[0], name)] + [os.path.join(root, b, os.path.basename(name))
                                                            for b in bases[1:]]
            found = [c for c in cands if os.path.isfile(c)]
            if not found:
                errors.append("%s line %d: no file for %s" % (rel, no, name))
            elif sha256_file(found[0]) != hx:
                errors.append("%s line %d: %s is listed with %s but %s is now %s"
                              % (rel, no, name, hx[:16], os.path.relpath(found[0], root), sha256_file(found[0])[:16]))
            else:
                n += 1
    if errors:
        raise Refused("node-side listing out of date (regenerate it, then fill again):\n  " + "\n  ".join(errors))
    return n


PLAN = "ops/g0/g0_plan.json"
# Slurm dependency types that release a job only when the named job has ENDED ("after" = once it has started).
END_DEPENDENCIES = frozenset(("afterany", "afterok", "afternotok", "aftercorr"))
# Plan job kinds that are not an evaluation of saves on a GPU (the E9 check-only draw samples step 0 of the BASE).
NOT_SAVE_EVALUATIONS = frozenset(("rl", "identity", "idcmp", "canary", "readout", "nll", "evalcpu", "evalmark"))


def _job_steps(job):
    """Steps a plan job evaluates (list of ints), or None if the job names none."""
    if isinstance(job.get("steps"), list):
        vals = job["steps"]
    elif isinstance(job.get("step"), int) and not isinstance(job.get("step"), bool):
        vals = [job["step"]]
    else:
        env = job.get("env") if isinstance(job.get("env"), dict) else {}
        raw = env.get("RP_STEPS", env.get("RP_STEP"))
        if not isinstance(raw, str) or not raw.strip():
            return None
        vals = raw.split(":")
    try:
        return [int(v) for v in vals]
    except (TypeError, ValueError):
        return None


def gate_step0_problems(plan):
    """What keeps the plan from evaluating the gate run's step 0 as section 4.1 says ([] = nothing)."""
    if not isinstance(plan, dict) or not isinstance(plan.get("jobs"), list):
        return ["the plan has no \"jobs\" list"]
    g, jobs = plan.get("gate_wave"), [j for j in plan["jobs"] if isinstance(j, dict)]
    by_key = {j.get("key"): j for j in jobs}
    rl = [j for j in jobs if j.get("kind") == "rl" and j.get("wave") == g]
    if g is None or len(rl) != 1:
        return ["the plan's gate wave (%r) does not hold exactly one RL job (%d)" % (g, len(rl))]
    rl_key, run = rl[0].get("key"), rl[0].get("run")
    evals = [j for j in jobs if j.get("run") == run and j.get("kind") not in NOT_SAVE_EVALUATIONS
             and (j.get("gpus") or 0) >= 1 and _job_steps(j) is not None]
    step0 = [j for j in evals if 0 in _job_steps(j)]
    problems = []
    if len(step0) != 1:
        problems.append("%d GPU evaluation job(s) of the gate run %s include step 0 (one is required)"
                        % (len(step0), run))
    for j in step0:
        if _job_steps(j) != [0]:
            problems.append("%s evaluates steps %s: the gate run's step 0 must be a job of its own"
                            % (j.get("key"), _job_steps(j)))
        if j.get("wave") != g:
            problems.append("%s is in wave %r, not in the gate wave %r" % (j.get("key"), j.get("wave"), g))
        seen, todo = set(), [j.get("key")]
        while todo:
            k = todo.pop()
            if k in seen or k not in by_key:
                continue
            seen.add(k)
            for dep in by_key[k].get("after") or []:
                if not isinstance(dep, dict):
                    continue
                if dep.get("key") == rl_key and dep.get("type") in END_DEPENDENCIES:
                    problems.append("%s waits (through %s, %s) for the end of the gate's RL job %s"
                                    % (j.get("key"), k, dep.get("type"), rl_key))
                todo.append(dep.get("key"))
    return problems


def check_gate_step0_evaluation(root):
    """Problems of the plan file of FILES with section 4.1 ([] if the plan is not in FILES)."""
    if PLAN not in FILES:
        return []
    try:
        plan = json.load(open(os.path.join(root, PLAN), encoding="utf-8"))
    except ValueError as e:
        return ["%s is not JSON: %s" % (PLAN, e)]
    return gate_step0_problems(plan)


def load_freeze(root):
    """The frozen prereg/freeze.py as a module (its match_template and placeholder_lines are reused)."""
    path = os.path.join(root, FREEZE)
    spec = importlib.util.spec_from_file_location("_rp_freeze_for_fill_v11", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build(root, values_rel=VALUES, allow_dry_run=False):
    """Return (filled text, {key: value}, dry_run flag); raises Refused."""
    tpath = os.path.join(root, TEMPLATE)
    if not os.path.isfile(tpath):
        raise Refused("%s does not exist" % TEMPLATE)
    text = open(tpath, encoding="utf-8").read()
    hash_keys, ops_keys = template_keys(text)
    unused = sorted(set(HASHED) - set(hash_keys))
    if unused:
        raise Refused("file(s) of FILES without a placeholder in the template: %s"
                      % ", ".join(HASHED[k] for k in unused))
    missing = [HASHED[k] for k in hash_keys if not os.path.isfile(os.path.join(root, HASHED[k]))]
    if missing:
        raise Refused("missing file(s): %s" % ", ".join(missing))
    listed = manifest_paths(root)
    want = set(FILES) | {FILLED}
    if set(listed) != want or len(listed) != len(set(listed)):
        raise Refused("%s does not list exactly the files of FILES plus %s\n  only in the manifest: %s\n"
                      "  only in FILES: %s" % (MANIFEST, FILLED, ", ".join(sorted(set(listed) - want)) or "-",
                                               ", ".join(sorted(want - set(listed))) or "-"))
    check_node_listings(root)
    ops, dry = read_values(root, values_rel, ops_keys, allow_dry_run)
    plan_problems = check_gate_step0_evaluation(root)
    if plan_problems and not dry:
        raise Refused("%s does not evaluate the gate run's step 0 as section 4.1 says (implement it in the plan "
                      "and the submitter, regenerate the plan, then fill again):\n  " % PLAN
                      + "\n  ".join(plan_problems))
    for p in plan_problems:
        print("WARNING (dry-run values; a final fill refuses): %s: %s" % (PLAN, p), file=sys.stderr)
    values = {k: sha256_file(os.path.join(root, HASHED[k])) for k in hash_keys}
    values.update(ops)
    filled = _KEY.sub(lambda m: values[m.group(1)], text)
    if "{{" in filled or "}}" in filled:
        raise Refused("a placeholder is left after filling")
    fz = load_freeze(root)
    if fz.placeholder_lines(filled):
        raise Refused("prereg/freeze.py still sees a placeholder in the result")
    try:
        got = fz.match_template(text, filled)
    except fz.FreezeError as e:
        raise Refused("the result is not an instance of the template under prereg/freeze.py: %s" % e)
    if got != values:
        diff = sorted(k for k in values if got.get(k) != values[k])
        raise Refused("prereg/freeze.py reads other values out of the result for: %s" % ", ".join(diff))
    return filled, values, dry


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=ROOT_DEFAULT, help="routeprog/ directory (default: parent of prereg/)")
    ap.add_argument("--values", default=VALUES, help="OP-smoke values file, relative to the root")
    ap.add_argument("--allow-dry-run-values", action="store_true",
                    help="accept a values file marked \"dry_run\": true (temporary copies only)")
    ap.add_argument("--list", action="store_true", help="print the template's placeholders and exit")
    ap.add_argument("--check", action="store_true",
                    help="exit 0 iff the filled file on disk equals the current fill; write nothing")
    a = ap.parse_args(argv)
    root = os.path.abspath(a.root)
    try:
        if a.list:
            text = open(os.path.join(root, TEMPLATE), encoding="utf-8").read()
            hash_keys, ops_keys = template_keys(text)
            for k in hash_keys:
                print("%-52s %s" % (k, HASHED[k]))
            for k in ops_keys:
                print(k)
            print("%d file hashes, %d OP-smoke values" % (len(hash_keys), len(ops_keys)))
            return 0
        filled, values, dry = build(root, a.values, a.allow_dry_run_values)
    except Refused as e:
        print("REFUSED:\n" + str(e))
        return 1
    dst = os.path.join(root, FILLED)
    if a.check:
        if not os.path.isfile(dst):
            print("FAIL: %s does not exist" % FILLED)
            return 1
        same = open(dst, encoding="utf-8").read() == filled
        print(("OK: %s is the current fill" if same else "FAIL: %s differs from the current fill") % FILLED)
        return 0 if same else 1
    for k in sorted(values):
        print("%-52s %s" % (k, values[k]))
    tmp = dst + ".tmp.%d" % os.getpid()
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(filled)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, dst)
    if dry:
        print("DRY-RUN VALUES: the OP-smoke numbers in %s are dummies; this file must never be frozen" % FILLED)
    print("all placeholders filled -> %s (sha256 %s)" % (FILLED, sha256_file(dst)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
