"""Post-freeze checks (v1.1, extended in v1.2). tests/test_freeze.py was written before the v1.0 freeze and two
of its tests assert that prereg/FREEZE_SHA256SUMS does not exist yet; after the freeze they fail by construction
(PREREG v1.1 §3.13). These tests check the frozen state instead.

PREREG v1.2 changes 12 files of the v1.1 listing, so `freeze.py --check` on the v1.1 listing cannot pass on the
working tree any more. Their v1.1 bytes are kept in ops/v12/v11_originals/; the v1.1 listing is checked on a copy of
the tree with those originals put back (against the posted hash), and the chain v1.1 -> v1.2 is checked file by file:
every v1.1 file has its v1.1 sha256 in the tree, or the v1.2 listing names it with its current sha256."""
import hashlib
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FREEZE = os.path.join(ROOT, "prereg", "freeze.py")
V10_POSTED = "dc5c2bfda392cf4c218a55d6100f404de8146aeaac1cf5d5ce515a571d7183b4"  # release prereg-v1.0
V11_POSTED = "aec275b53843ee0fcde8ae4b686a646d77335c7cc61ae79896fa915968a95754"  # release prereg-v1.1
V11_SUMS = "prereg/FREEZE_SHA256SUMS_v1.1"
V11_MANIFEST = "prereg/freeze_manifest_v1.1.txt"
V12_SUMS = "prereg/FREEZE_SHA256SUMS_v1.2"
V12_MANIFEST = "prereg/freeze_manifest_v1.2.txt"
ORIGINALS = os.path.join(ROOT, "ops", "v12", "v11_originals")


def run(*args, root=ROOT):
    p = subprocess.run([sys.executable, "-I", FREEZE, "--root", root] + list(args),
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    return p.returncode, p.stdout


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def listing(rel):
    out = {}
    with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
        for line in f:
            h, p = line.rstrip("\n").split("  ", 1)
            out[p] = h
    return out


def test_v10_listing_verifies_against_the_posted_hash():
    rc, out = run("--check", "--expect", V10_POSTED)
    assert rc == 0, out
    assert "OK: 46 of 46 files verified" in out


def test_v10_check_refuses_a_wrong_posted_hash():
    rc, out = run("--check", "--expect", "0" * 64)
    assert rc != 0, out


def test_v11_listing_is_the_posted_one():
    assert sha(os.path.join(ROOT, V11_SUMS)) == V11_POSTED


def test_v11_originals_have_their_v11_sha256():
    """Every file kept in ops/v12/v11_originals/ has the sha256 the v1.1 listing gives it."""
    l11 = listing(V11_SUMS)
    seen = 0
    for d, _, files in os.walk(ORIGINALS):
        for f in files:
            if f == "README.md" and d == ORIGINALS:
                continue
            rel = os.path.relpath(os.path.join(d, f), ORIGINALS).replace(os.sep, "/")
            assert rel in l11, rel
            assert sha(os.path.join(d, f)) == l11[rel], rel
            seen += 1
    assert seen == 12


def test_v11_listing_verifies_on_the_tree_with_its_originals(tmp_path):
    """freeze.py --check --expect <posted v1.1 hash> on a copy of the v1.1 files: the tree's copy where it is
    unchanged, the kept original where v1.2 changed it."""
    l11 = listing(V11_SUMS)
    for rel in list(l11) + [V11_SUMS]:
        src = os.path.join(ORIGINALS, rel)
        if not os.path.exists(src):
            src = os.path.join(ROOT, rel)
        dst = tmp_path / rel
        os.makedirs(dst.parent, exist_ok=True)
        shutil.copy2(src, dst)
    rc, out = run("--check", "--manifest", V11_MANIFEST, "--sums", V11_SUMS, "--expect", V11_POSTED, root=str(tmp_path))
    assert rc == 0, out


def test_chain_v11_to_v12():
    """Before the v1.2 freeze: nothing to chain. After it: every v1.1 file is unchanged in the tree or listed again
    in v1.2 at its current sha256, and the v1.2 listing verifies on the tree."""
    if not os.path.exists(os.path.join(ROOT, V12_SUMS)):
        return
    l11, l12 = listing(V11_SUMS), listing(V12_SUMS)
    for rel, want in l11.items():
        cur = sha(os.path.join(ROOT, rel)) if os.path.exists(os.path.join(ROOT, rel)) else None
        assert cur == want or (rel in l12 and l12[rel] == cur), rel
    rc, out = run("--check", "--manifest", V12_MANIFEST, "--sums", V12_SUMS)
    assert rc == 0, out
