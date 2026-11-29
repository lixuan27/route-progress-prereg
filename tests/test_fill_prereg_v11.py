"""Tests of prereg/fill_prereg_v11.py (PREREG v1.1 fill script). Standard library + pytest.

The synthetic cases build a small tree in a temporary directory (a copy of the frozen prereg/freeze.py,
a two-file template, a manifest, a values file) and never write into the project. The real-tree cases
only read: they check that the template, the script's FILES and the v1.1 manifest describe the same
set of files, so that the document cannot be filled with a file left out.
"""
import hashlib
import importlib.util
import json
import os
import re
import shutil

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


@pytest.fixture
def fill():
    return load(os.path.join(ROOT, "prereg", "fill_prereg_v11.py"), "_fill_v11_under_test")


@pytest.fixture
def freeze():
    return load(os.path.join(ROOT, "prereg", "freeze.py"), "_freeze_for_fill_test")


def write(root, rel, text):
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def make_tree(tmp_path, fill, monkeypatch, template=None, values=None, dry_run=False, manifest=None,
              runbook_sha="current"):
    """A small tree: two hashed files, one OP-smoke value. Returns its root."""
    root = str(tmp_path / "tree")
    files = ("a/one.txt", "prereg/PREREG_v1.1.md")
    monkeypatch.setattr(fill, "FILES", files)
    monkeypatch.setattr(fill, "HASHED", {fill.key_of(p): p for p in files})
    os.makedirs(os.path.join(root, "prereg"))
    shutil.copy(os.path.join(ROOT, "prereg", "freeze.py"), os.path.join(root, "prereg", "freeze.py"))
    write(root, "a/one.txt", "one\n")
    write(root, fill.RUNBOOK, "runbook, final\n")
    if template is None:
        template = ("# doc\n\n| File and role | sha256 |\n|---|---|\n"
                    "| a/one.txt (a file) | {{%s}} |\n| prereg/PREREG_v1.1.md (template) | {{%s}} |\n\n"
                    "Step time {{OPSMOKE_step_s}} s, again {{OPSMOKE_step_s}}.\n"
                    % (fill.key_of("a/one.txt"), fill.key_of("prereg/PREREG_v1.1.md")))
    write(root, fill.TEMPLATE, template)
    if manifest is None:
        manifest = "# m\n" + "\n".join(files + (fill.FILLED,)) + "\n"
    write(root, fill.MANIFEST, manifest)
    if values is None:
        values = {"OPSMOKE_step_s": "54.2"}
    rb = sha(os.path.join(root, fill.RUNBOOK)) if runbook_sha == "current" else runbook_sha
    doc = {"dry_run": dry_run, "values": values,
           "source": {"runbook": fill.RUNBOOK, "runbook_sha256": rb, "filled_by": "test", "filled_at": "now"}}
    write(root, fill.VALUES, json.dumps(doc))
    return root


def refused(fill, root, **kw):
    with pytest.raises(fill.Refused) as e:
        fill.build(root, **kw)
    return str(e.value)


# ------------------------------------------------------------------------------------------------
# synthetic tree
# ------------------------------------------------------------------------------------------------

def test_fill_writes_hashes_and_values_and_is_an_instance_for_the_frozen_freeze(tmp_path, fill, freeze,
                                                                                 monkeypatch):
    root = make_tree(tmp_path, fill, monkeypatch)
    assert fill.main(["--root", root]) == 0
    out = open(os.path.join(root, fill.FILLED), encoding="utf-8").read()
    assert "{{" not in out
    assert "| a/one.txt (a file) | %s |" % sha(os.path.join(root, "a/one.txt")) in out
    assert "| prereg/PREREG_v1.1.md (template) | %s |" % sha(os.path.join(root, fill.TEMPLATE)) in out
    assert "Step time 54.2 s, again 54.2." in out
    template = open(os.path.join(root, fill.TEMPLATE), encoding="utf-8").read()
    got = freeze.match_template(template, out)
    assert got["OPSMOKE_step_s"] == "54.2"
    # the frozen freeze.py accepts the result: rules 1-6 on the small tree
    notes = freeze.check_filled(root, fill.FILLED, fill.TEMPLATE,
                                set(freeze.parse_manifest(open(os.path.join(root, fill.MANIFEST)).read())), {})
    assert any("2 table-row" in n for n in notes), notes
    assert fill.main(["--root", root, "--check"]) == 0
    write(root, "a/one.txt", "changed\n")
    assert fill.main(["--root", root, "--check"]) == 1


def test_a_missing_or_null_value_refuses_and_nothing_is_written(tmp_path, fill, monkeypatch):
    root = make_tree(tmp_path, fill, monkeypatch, values={"OPSMOKE_step_s": None})
    assert "no value" in refused(fill, root)
    assert fill.main(["--root", root]) == 1
    assert not os.path.exists(os.path.join(root, fill.FILLED))
    for bad in ({}, {"OPSMOKE_step_s": ""}, {"OPSMOKE_step_s": 54.2}, {"OPSMOKE_step_s": " 54"},
                {"OPSMOKE_step_s": "5|4"}, {"OPSMOKE_step_s": "{{x}}"}, {"OPSMOKE_step_s": "a\nb"},
                {"OPSMOKE_step_s": "x" * 81}):
        write(root, fill.VALUES, json.dumps({"dry_run": False, "values": bad, "source": {}}))
        assert "OPSMOKE_step_s" in refused(fill, root), bad
    os.remove(os.path.join(root, fill.VALUES))
    assert "does not exist" in refused(fill, root)
    assert not os.path.exists(os.path.join(root, fill.FILLED))


def test_a_refused_fill_leaves_an_existing_filled_file_untouched(tmp_path, fill, monkeypatch):
    root = make_tree(tmp_path, fill, monkeypatch)
    assert fill.main(["--root", root]) == 0
    before = sha(os.path.join(root, fill.FILLED))
    write(root, fill.VALUES, json.dumps({"dry_run": False, "values": {"OPSMOKE_step_s": None}, "source": {}}))
    assert fill.main(["--root", root]) == 1
    assert sha(os.path.join(root, fill.FILLED)) == before
    assert [n for n in os.listdir(os.path.join(root, "prereg")) if ".tmp." in n] == []


def test_a_value_the_template_does_not_use_refuses(tmp_path, fill, monkeypatch):
    root = make_tree(tmp_path, fill, monkeypatch, values={"OPSMOKE_step_s": "54.2", "OPSMOKE_other": "1"})
    assert "OPSMOKE_other" in refused(fill, root)


def test_dummy_values_need_the_flag_and_final_values_need_the_runbook_hash(tmp_path, fill, monkeypatch):
    root = make_tree(tmp_path, fill, monkeypatch, dry_run=True, runbook_sha=None)
    assert "dry_run" in refused(fill, root)
    text, values, dry = fill.build(root, allow_dry_run=True)
    assert dry is True and "54.2" in text
    root2 = make_tree(tmp_path / "b", fill, monkeypatch, runbook_sha="0" * 64)
    assert "runbook_sha256" in refused(fill, root2)
    write(root2, fill.RUNBOOK, "runbook, edited after the values were read\n")
    assert "runbook_sha256" in refused(fill, root2)
    doc = json.load(open(os.path.join(root2, fill.VALUES)))
    doc["source"]["runbook_sha256"] = sha(os.path.join(root2, fill.RUNBOOK))
    doc["source"]["filled_by"] = ""
    write(root2, fill.VALUES, json.dumps(doc))
    assert "filled_by" in refused(fill, root2)
    doc["dry_run"] = "no"
    write(root2, fill.VALUES, json.dumps(doc))
    assert "dry_run" in refused(fill, root2)


@pytest.mark.parametrize("value", ["TBD", "null", "None", "?", "<pending>", "n/a", "OPSMOKE_step_s",
                                   "DUMMY-05", "todo: read the runbook", "--"])
def test_a_stand_in_word_is_not_a_final_value(tmp_path, fill, monkeypatch, value):
    root = make_tree(tmp_path, fill, monkeypatch, values={"OPSMOKE_step_s": value})
    assert "stand-in" in refused(fill, root)
    assert fill.main(["--root", root]) == 1
    assert not os.path.exists(os.path.join(root, fill.FILLED))


@pytest.mark.parametrize("value", ["not measured", "not run", "54.2", "0", "pass", "70", "602297",
                                   "2 of 2", "3.6e-05", "pass (prep 6 waived)"])
def test_results_and_declared_absences_are_final_values(tmp_path, fill, monkeypatch, value):
    root = make_tree(tmp_path, fill, monkeypatch, values={"OPSMOKE_step_s": value})
    assert fill.main(["--root", root]) == 0
    assert ("Step time %s s" % value) in open(os.path.join(root, fill.FILLED), encoding="utf-8").read()


def test_dummy_words_stay_usable_for_a_dry_run_on_a_copy(tmp_path, fill, monkeypatch):
    root = make_tree(tmp_path, fill, monkeypatch, values={"OPSMOKE_step_s": "DUMMY-05"}, dry_run=True)
    assert "dry_run" in refused(fill, root)
    assert fill.main(["--root", root, "--allow-dry-run-values"]) == 0


def test_a_hand_edited_filled_file_fails_the_check_that_freeze_cannot_make(tmp_path, fill, freeze, monkeypatch):
    """mechanics FM-1: the frozen freeze.py accepts any text in place of an OP-smoke value; `--check` here
    is the step of the freeze procedure that does not."""
    root = make_tree(tmp_path, fill, monkeypatch)
    assert fill.main(["--root", root]) == 0
    dst = os.path.join(root, fill.FILLED)
    text = open(dst, encoding="utf-8").read()
    write(root, fill.FILLED, text.replace("54.2", "9.99"))
    template = open(os.path.join(root, fill.TEMPLATE), encoding="utf-8").read()
    assert freeze.match_template(template, open(dst, encoding="utf-8").read())["OPSMOKE_step_s"] == "9.99"
    assert fill.main(["--root", root, "--check"]) == 1


def test_unknown_and_colon_placeholders_refuse(tmp_path, fill, freeze, monkeypatch):
    base = ("| a/one.txt (a file) | {{%s}} |\n| prereg/PREREG_v1.1.md (t) | {{%s}} |\n{{OPSMOKE_step_s}}\n"
            % (fill.key_of("a/one.txt"), fill.key_of("prereg/PREREG_v1.1.md")))
    for extra, word in (("{{OPSMOKE:step}}\n", "outside a {{NAME}} placeholder"), ("{{NOT_KNOWN}}\n", "unknown"),
                        ("{{...}}\n", "outside"), ("a stray }} here\n", "outside")):
        root = make_tree(tmp_path / str(abs(hash(extra))), fill, monkeypatch, template=base + extra)
        assert word in refused(fill, root), extra
    # why the colon spelling is refused: the frozen freeze.py does not see it as a placeholder, so a
    # filled file could never be an instance of such a template
    with pytest.raises(freeze.FreezeError):
        freeze.match_template("x {{OPSMOKE:step}} y {{A}} z\n", "x 54.2 y 1 z\n")
    assert freeze.match_template("x {{OPSMOKE_step}} y {{A}} z\n", "x 54.2 y 1 z\n") == {"OPSMOKE_step": "54.2",
                                                                                         "A": "1"}


def test_manifest_and_files_must_agree_and_every_file_needs_a_placeholder(tmp_path, fill, monkeypatch):
    root = make_tree(tmp_path, fill, monkeypatch,
                     manifest="a/one.txt\nprereg/PREREG_v1.1.md\nprereg/PREREG_v1.1.filled.md\nb/extra.txt\n")
    assert "b/extra.txt" in refused(fill, root)
    root = make_tree(tmp_path / "c", fill, monkeypatch, manifest="a/one.txt\nprereg/PREREG_v1.1.filled.md\n")
    assert "only in FILES: prereg/PREREG_v1.1.md" in refused(fill, root)
    root = make_tree(tmp_path / "d", fill, monkeypatch,
                     template="| a/one.txt (a file) | {{%s}} |\n{{OPSMOKE_step_s}}\n" % fill.key_of("a/one.txt"))
    assert "without a placeholder" in refused(fill, root)
    root = make_tree(tmp_path / "e", fill, monkeypatch)
    os.remove(os.path.join(root, "a/one.txt"))
    assert "missing file" in refused(fill, root)


def test_node_side_listings_are_checked_line_by_line(tmp_path, fill, monkeypatch):
    root = make_tree(tmp_path, fill, monkeypatch)
    files = fill.FILES + ("rl/SHA256SUMS.rl",)
    monkeypatch.setattr(fill, "FILES", files)
    write(root, "rl/new.py", "new\n")
    write(root, "s0/rl_recipe/frozen.py", "frozen\n")
    good = "%s  new.py\n%s  config/frozen.py\n" % (sha(os.path.join(root, "rl/new.py")),
                                                   sha(os.path.join(root, "s0/rl_recipe/frozen.py")))
    write(root, "rl/SHA256SUMS.rl", good)
    assert fill.check_node_listings(root) == 2
    write(root, "rl/new.py", "edited after the listing was written\n")
    with pytest.raises(fill.Refused) as e:
        fill.check_node_listings(root)
    assert "line 1" in str(e.value) and "new.py" in str(e.value)
    for bad, word in ((good.replace("new.py", "gone.py"), "no file"), ("not a listing line\n", "malformed"),
                      ("%s  ../x\n" % ("0" * 64), "malformed"), ("", "lists no file")):
        write(root, "rl/new.py", "new\n")
        write(root, "rl/SHA256SUMS.rl", bad)
        with pytest.raises(fill.Refused) as e:
            fill.check_node_listings(root)
        assert word in str(e.value), bad


GATE = "base__lrx1__s0"


def gate_plan(step0_wave=1, step0_steps=(0,), cpu_after="after", later_steps=(20, 40, 60), extra_step0=False):
    """A small plan in the shape of ops/g0/g0_plan.json: the gate RL job in wave 1, the step-0 evaluation of the
    gate run (CPU stage + GPU job), its later evaluation and an E9 draw in wave 4."""
    rl = {"key": "rl__" + GATE, "kind": "rl", "run": GATE, "wave": 1, "gpus": 4, "after": []}
    cpu0 = {"key": "evalcpu__%s__step0" % GATE, "kind": "evalcpu", "run": GATE, "step": 0, "wave": step0_wave,
            "gpus": 0, "after": [{"key": rl["key"], "type": cpu_after}]}
    gpu0 = {"key": "evalrun0__" + GATE, "kind": "evalrun", "run": GATE, "steps": list(step0_steps),
            "wave": step0_wave, "gpus": 2, "after": [{"key": cpu0["key"], "type": "afterok"}]}
    later = {"key": "evalrun__" + GATE, "kind": "evalrun", "run": GATE, "steps": list(later_steps), "wave": 4,
             "gpus": 2, "after": [{"key": rl["key"], "type": "afterany"}]}
    e9 = {"key": "identity__" + GATE, "kind": "identity", "run": GATE, "wave": 4, "gpus": 1, "after": [],
          "env": {"RP_MODE": "eval", "RP_STEP": "0"}}
    other = {"key": "evalrun__other__s0", "kind": "evalrun", "run": "other__s0", "steps": [0, 20, 40, 60],
             "wave": 4, "gpus": 2, "after": [{"key": "rl__other__s0", "type": "afterany"}]}
    jobs = [rl, cpu0, gpu0, later, e9, other]
    if extra_step0:
        jobs.append({"key": "evalgpu__%s__again" % GATE, "kind": "eval", "run": GATE, "wave": 4, "gpus": 2,
                     "after": [], "env": {"RP_MODE": "eval", "RP_STEPS": "0"}})
    return {"gate_wave": 1, "jobs": jobs}


def test_gate_step0_evaluation_of_the_plan(fill):
    """Section 4.1 step b': the gate run's step 0 is evaluated in the gate wave by a job of its own that does
    not wait for the end of the RL job; the E9 draw of the base and other runs' step 0 do not count."""
    assert fill.gate_step0_problems(gate_plan()) == []
    # the plan of 2026-11-29 01:58: one GPU job over the four saves, in wave 4, after the end of the RL job
    old = gate_plan(step0_wave=4, step0_steps=(0, 20, 40, 60), cpu_after="afterany", later_steps=())
    problems = " | ".join(fill.gate_step0_problems(old))
    assert "job of its own" in problems and "not in the gate wave" in problems and "for the end of" in problems
    for kw, word in (({"step0_wave": 4}, "not in the gate wave"), ({"cpu_after": "afterok"}, "for the end of"),
                     ({"cpu_after": "afterany"}, "for the end of"), ({"step0_steps": (0, 20)}, "job of its own"),
                     ({"later_steps": (0, 20, 40, 60)}, "2 GPU evaluation job(s)"),
                     ({"extra_step0": True}, "2 GPU evaluation job(s)")):
        assert word in " | ".join(fill.gate_step0_problems(gate_plan(**kw))), kw
    none = gate_plan()
    none["jobs"] = [j for j in none["jobs"] if j["key"] != "evalrun0__" + GATE]
    assert "0 GPU evaluation job(s)" in " | ".join(fill.gate_step0_problems(none))
    two_rl = gate_plan()
    two_rl["jobs"].append({"key": "rl__x", "kind": "rl", "run": "x", "wave": 1, "gpus": 4, "after": []})
    assert "exactly one RL job" in " | ".join(fill.gate_step0_problems(two_rl))
    assert fill.gate_step0_problems({"gate_wave": 1}) == ["the plan has no \"jobs\" list"]


def test_a_plan_without_the_gate_step0_evaluation_refuses_a_final_fill_only(tmp_path, fill, monkeypatch, capsys):
    root = make_tree(tmp_path, fill, monkeypatch)
    files = fill.FILES + (fill.PLAN,)
    monkeypatch.setattr(fill, "FILES", files)
    monkeypatch.setattr(fill, "HASHED", {fill.key_of(p): p for p in files})
    template = open(os.path.join(root, fill.TEMPLATE), encoding="utf-8").read()
    write(root, fill.TEMPLATE, template + "\n| %s (plan) | {{%s}} |\n" % (fill.PLAN, fill.key_of(fill.PLAN)))
    write(root, fill.MANIFEST, "\n".join(files + (fill.FILLED,)) + "\n")
    write(root, fill.PLAN, json.dumps(gate_plan(step0_wave=4, step0_steps=(0, 20, 40, 60), cpu_after="afterany",
                                                later_steps=())))
    assert "gate run's step 0" in refused(fill, root)
    assert fill.main(["--root", root]) == 1 and not os.path.exists(os.path.join(root, fill.FILLED))
    doc = json.load(open(os.path.join(root, fill.VALUES)))
    doc["dry_run"] = True
    write(root, fill.VALUES, json.dumps(doc))
    capsys.readouterr()
    assert fill.main(["--root", root, "--allow-dry-run-values"]) == 0
    assert "WARNING (dry-run values; a final fill refuses)" in capsys.readouterr().err
    doc["dry_run"] = False
    write(root, fill.VALUES, json.dumps(doc))
    write(root, fill.PLAN, json.dumps(gate_plan()))
    assert fill.main(["--root", root]) == 0


# ------------------------------------------------------------------------------------------------
# real tree (read only)
# ------------------------------------------------------------------------------------------------

def test_real_plan_check_runs_and_names_the_gate_run(fill):
    """The check reads the real plan without error; any problem it reports names the gate run (the final plan
    reports none)."""
    problems = fill.check_gate_step0_evaluation(ROOT)
    assert isinstance(problems, list)
    for p in problems:
        assert "delphi-1e21-3.4Bparams-46.3Btokens__lrx1__s0" in p, p

def test_real_node_side_listings_match_their_files(fill):
    # 16 lines of rl/SHA256SUMS.rl (7 new files, 9 recipe copies) + 6 of rp_g0_SHA256SUMS
    assert fill.check_node_listings(ROOT) == 22


def test_every_recipe_copy_of_the_rl_listing_is_pinned_by_a_freeze_listing(fill):
    """Final review F1: the text said all nine recipe copies that rl/SHA256SUMS.rl names are pinned by v1.0 through
    s0/rl_recipe/SHA256SUMS. gpu_memory_plan.csv is in no listing of v1.0; without a row of its own no freeze
    listing held it. Every recipe copy must be either a line of v1.0's nested listing with the same sha256, or a
    file of FILES (and so of the v1.1 manifest)."""
    v10 = {}
    for line in open(os.path.join(ROOT, "s0/rl_recipe/SHA256SUMS"), encoding="utf-8").read().splitlines():
        if line.strip():
            hx, name = line.split(None, 1)
            v10[os.path.basename(name.strip().lstrip("*"))] = hx
    copies, by_v11 = [], []
    for line in open(os.path.join(ROOT, "rl/SHA256SUMS.rl"), encoding="utf-8").read().splitlines():
        if not line.strip():
            continue
        hx, name = line.split(None, 1)
        name = name.strip().lstrip("*")
        if os.path.isfile(os.path.join(ROOT, "rl", name)):
            continue                                         # a file of rl/ itself: a row of section 1
        base = os.path.basename(name)
        assert os.path.isfile(os.path.join(ROOT, "s0/rl_recipe", base)), name
        copies.append(base)
        if v10.get(base) == hx:
            continue
        assert "s0/rl_recipe/" + base in fill.FILES, "%s is pinned by no freeze listing" % name
        assert sha(os.path.join(ROOT, "s0/rl_recipe", base)) == hx
        by_v11.append(base)
    assert len(copies) == 9 and by_v11 == ["gpu_memory_plan.csv"]
    manifest = open(os.path.join(ROOT, fill.MANIFEST), encoding="utf-8").read().splitlines()
    assert "s0/rl_recipe/gpu_memory_plan.csv" in manifest
    template = open(os.path.join(ROOT, fill.TEMPLATE), encoding="utf-8").read()
    assert "{{SHA_S0_RL_RECIPE_GPU_MEMORY_PLAN_CSV}}" in template and "eight of them are copies of files pinned by v1.0" in template


def test_real_template_files_and_manifest_describe_the_same_files(fill, freeze):
    template = open(os.path.join(ROOT, fill.TEMPLATE), encoding="utf-8").read()
    hash_keys, ops_keys = fill.template_keys(template)
    assert sorted(hash_keys) == sorted(fill.HASHED)
    listed = freeze.parse_manifest(open(os.path.join(ROOT, fill.MANIFEST), encoding="utf-8").read())
    assert set(listed) == set(fill.FILES) | {fill.FILLED}
    v10 = set(freeze.parse_manifest(open(os.path.join(ROOT, "prereg", "freeze_manifest.txt")).read()))
    assert not (set(listed) & v10), "a v1.0 file is listed again"
    for p in fill.FILES:
        assert os.path.isfile(os.path.join(ROOT, p)), p
    # every file of FILES is a two-cell table row that the frozen freeze.py will re-hash (its rule 4)
    row = re.compile(r"^\|\s*([^|`\s]+)[^|]*\|\s*\{\{(SHA_[A-Za-z0-9_]+)\}\}\s*\|\s*$")
    rows = dict(m.groups() for m in map(row.match, template.splitlines()) if m)
    assert rows == {p: fill.key_of(p) for p in fill.FILES}
    assert fill.SELF in fill.FILES and fill.VALUES in fill.FILES and fill.MANIFEST in fill.FILES
    # no placeholder key of v1.1 collides with a key of the frozen v1.0 fill script
    v10_fill = load(os.path.join(ROOT, "prereg", "fill_prereg.py"), "_fill_v10_for_test")
    assert not (set(v10_fill.HASHED) | set(v10_fill.LITERAL)) & (set(hash_keys) | set(ops_keys))


def test_real_values_file_has_one_entry_per_opsmoke_placeholder(fill):
    template = open(os.path.join(ROOT, fill.TEMPLATE), encoding="utf-8").read()
    _, ops_keys = fill.template_keys(template)
    doc = json.load(open(os.path.join(ROOT, fill.VALUES), encoding="utf-8"))
    assert sorted(doc["values"]) == sorted(ops_keys)
    assert sorted(doc["describe"]) == sorted(ops_keys)
    assert doc["dry_run"] is False
    if any(v is None for v in doc["values"].values()):
        # before the OP smoke numbers are typed in, the real tree must refuse to fill
        with pytest.raises(fill.Refused):
            fill.build(ROOT)


def test_real_value_descriptions_never_suggest_a_refused_word(fill):
    """A description that tells the typist to write 'n/a' or 'none' would make the final fill refuse;
    every quoted word suggested in a description must be accepted as a final value."""
    doc = json.load(open(os.path.join(ROOT, fill.VALUES), encoding="utf-8"))
    for k, text in doc["describe"].items():
        for word in re.findall(r"'([^']+)'", text):
            if "<" in word:            # a pattern such as '<device_id_added> / <groups created>'
                continue
            assert not fill.stand_in(word), (k, word)


def test_real_template_has_no_full_hash_outside_what_freeze_checks(freeze):
    """A 64-hex string in the template is either a v1.0 citation that freeze.py verifies or a mistake."""
    template = open(os.path.join(ROOT, "prereg", "PREREG_v1.1.md"), encoding="utf-8").read()
    cited = dict(hit for line in template.splitlines() for hit in freeze._INLINE.findall(line))  # per line, as freeze.py
    for hx in set(re.findall(r"\b[0-9a-f]{64}\b", template)):
        paths = [p for p, h in cited.items() if h == hx]
        assert paths, "a full sha256 that freeze.py will not verify: %s" % hx
        for p in paths:
            assert sha(os.path.join(ROOT, p)) == hx, p
