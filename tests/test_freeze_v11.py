"""Post-freeze checks (v1.1). tests/test_freeze.py was written before the v1.0 freeze and two of its
tests assert that prereg/FREEZE_SHA256SUMS does not exist yet; after the freeze they fail by
construction (PREREG v1.1 §3.13). These tests check the frozen state instead."""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FREEZE = os.path.join(ROOT, "prereg", "freeze.py")
V10_POSTED = "dc5c2bfda392cf4c218a55d6100f404de8146aeaac1cf5d5ce515a571d7183b4"  # release prereg-v1.0


def run(*args):
    p = subprocess.run([sys.executable, "-I", FREEZE, "--root", ROOT] + list(args),
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    return p.returncode, p.stdout


def test_v10_listing_verifies_against_the_posted_hash():
    rc, out = run("--check", "--expect", V10_POSTED)
    assert rc == 0, out
    assert "OK: 46 of 46 files verified" in out


def test_v10_check_refuses_a_wrong_posted_hash():
    rc, out = run("--check", "--expect", "0" * 64)
    assert rc != 0, out


def test_v11_listing_verifies_if_present():
    sums = os.path.join(ROOT, "prereg", "FREEZE_SHA256SUMS_v1.1")
    manifest = os.path.join(ROOT, "prereg", "freeze_manifest_v1.1.txt")
    if not os.path.exists(sums):
        return  # before the v1.1 freeze there is nothing to check
    rc, out = run("--check", "--manifest", os.path.relpath(manifest, ROOT),
                  "--sums", os.path.relpath(sums, ROOT))
    assert rc == 0, out
