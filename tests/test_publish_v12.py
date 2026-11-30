"""Tests of prereg/publish_v12.py. Run from routeprog/:

    /usr/bin/python3 -m pytest -q -p no:cacheprovider tests/test_publish_v12.py; echo rc=$?

No test touches the network or the keychain. `--stage` / `--dry-run` are run with token(), api() and git made to
fail the test when called; `publish` is run against a fake GitHub API and a LOCAL bare repository that holds a
"v1.0" commit and a "v1.1" commit (tagged). Every test works on a temporary tree with its own v1.0, v1.1 and v1.2
listings (the sha256 constants of the posted listings are replaced for the test), so nothing here needs the v1.2
listing of the real tree. The strings that the scans must refuse (a token, an address, a cluster path, a cluster
name) are built at run time, so that this file passes the scans itself: it is part of the upload set.
"""
import hashlib
import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "prereg"))
import publish_v12 as P          # noqa: E402

CLUSTER_PATH = "/public" + "/ho" + "me/someone/project/x.py"
LOGIN, ACCOUNT = P.OWNER[:6], "ma" + "yi"                  # cluster identifiers, built at run time as well
TOKEN = "gh" + "p_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4"
ADDRESS = "some.one" + "@" + "example.org"
REAL_FREEZE_CHECK = P.freeze_check                         # the autouse fixture below stands in for it
REAL_V10_SHA, REAL_V11_SHA = P.V10_SUMS_SHA256, P.V11_SUMS_SHA256

# the fake history. v1.1 posted PREFLIGHT (old content), TESTQ and READOUT; it listed and withheld RUNLIB.
PREFLIGHT, TESTQ, READOUT, RUNLIB, NEWFILE = ("rl/rp_preflight.py", "tests/test_q_package.py", "src/rp_readout.py",
                                              "rl/rp_runlib.py", "ops/g0/decisions.json")
OLD_PREFLIGHT = b"print('preflight of v1.1')\n"
V10_FILES = {"prereg/PREREG_v1.0.filled.md": b"# prereg v1.0\n", "README.md": b"# v1.0 readme\n"}
V10_LISTING = ("%s  prereg/PREREG_v1.0.filled.md\n" % hashlib.sha256(V10_FILES["prereg/PREREG_v1.0.filled.md"]).hexdigest()).encode()
V11_POSTED = {PREFLIGHT: OLD_PREFLIGHT, TESTQ: b"def test_x():\n    assert True\n", READOUT: b"print('readout')\n",
              "README_v1.1.md": b"# v1.1 readme\n"}
POSTED = {                                                 # what v1.2 lists and posts
    P.DOC: b"# prereg v1.2\nthe placeholder syntax {{...}} is not used here\n",
    PREFLIGHT: b"print('preflight of v1.2')\n",            # superseded: v1.1 posted it, v1.2 changes it
    TESTQ: V11_POSTED[TESTQ],                              # listed again, byte-identical
    NEWFILE: b'{"engine": "x"}\n',                         # new in v1.2
}


def sha(b):
    return hashlib.sha256(b).hexdigest()


V11_LISTING = "".join("%s  %s\n" % (h, f) for f, h in sorted({
    PREFLIGHT: sha(OLD_PREFLIGHT), TESTQ: sha(V11_POSTED[TESTQ]), READOUT: sha(V11_POSTED[READOUT]),
    RUNLIB: sha(b"runlib of v1.1\n")}.items())).encode()


@pytest.fixture(autouse=True)
def fake_history(monkeypatch):
    """The posted listings of v1.0 and v1.1 are the fake ones of this file; `freeze.py --check` is stood in for (it
    has its own test, which sets the exit code)."""
    calls = []
    monkeypatch.setattr(P, "V10_SUMS_SHA256", sha(V10_LISTING))
    monkeypatch.setattr(P, "V11_SUMS_SHA256", sha(V11_LISTING))
    monkeypatch.setattr(P, "freeze_check", lambda root: calls.append(root) or (0, ""))
    return calls


def make_tree(root, extra=None, drop=(), v11_listing=V11_LISTING):
    files = dict(POSTED)
    files.update({w: ("withheld content of %s\n" % w).encode() for w in P.WITHHELD})
    files.update(extra or {})
    for d in drop:
        files.pop(d)
    for rel, data in files.items():
        p = os.path.join(str(root), rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(data)
    listing = "".join("%s  %s\n" % (sha(files[rel]), rel) for rel in sorted(files))
    os.makedirs(os.path.join(str(root), "prereg"), exist_ok=True)
    with open(os.path.join(str(root), P.SUMS), "w", encoding="utf-8") as f:
        f.write(listing)
    if v11_listing is not None:
        with open(os.path.join(str(root), P.V11_SUMS), "wb") as f:
            f.write(v11_listing)
    return files, listing


def walk(d):
    out = []
    for base, _, names in os.walk(str(d)):
        out += [os.path.relpath(os.path.join(base, n), str(d)).replace(os.sep, "/") for n in names if ".git" not in base.split(os.sep)]
    return sorted(out)


def no_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network, keychain or git touched")
    monkeypatch.setattr(P, "token", boom)
    monkeypatch.setattr(P, "api", boom)
    monkeypatch.setattr(P, "git", boom)
    monkeypatch.setattr(P.subprocess, "run", boom)


# ----------------------------------------------------------------------------------------------
# --stage / --dry-run: the exact upload set, built locally
# ----------------------------------------------------------------------------------------------
def test_constants_are_the_ones_the_submitter_and_the_posted_releases_use():
    assert (P.REPO, P.TAG, P.SUMS, P.README) == ("route-progress-prereg", "prereg-v1.2", "prereg/FREEZE_SHA256SUMS_v1.2", "README_v1.2.md")
    assert P.RESULT == "prereg/publish_result_v1.2.json" and P.RESULT_KEY == "freeze_sums_v12_sha256"
    assert (P.V11_SUMS, P.V10_SUMS, P.V11_TAG) == ("prereg/FREEZE_SHA256SUMS_v1.1", "prereg/FREEZE_SHA256SUMS", "prereg-v1.1")
    assert REAL_V11_SHA == "aec275b53843ee0fcde8ae4b686a646d77335c7cc61ae79896fa915968a95754"
    assert REAL_V10_SHA == "dc5c2bfda392cf4c218a55d6100f404de8146aeaac1cf5d5ce515a571d7183b4"
    assert (P.MANIFEST, P.DOC) == ("prereg/freeze_manifest_v1.2.txt", "prereg/PREREG_v1.2.md")
    assert P.NEVER_POST == ("s0/audit_v2/audit_v2_key.json",)
    assert sorted(P.WITHHELD) == sorted([
        "rl/rp_runlib.py", "rl/launch_rl.sh", "cluster/sbatch/rp_g0_readout.sbatch", "cluster/rp_g0_submit.py",
        "cluster/rp_build_env.sh", "tests/test_o_package.py", "tests/test_p_package.py", "tests/test_readout_pipeline.py"])
    assert set(P.WITHHELD.values()) == {P._PATHS, P._IDENT} and len(P.V11_WITHHELD) == 15
    # the listings of the real tree, where it has them (a public copy has both), are the posted ones
    for rel, want in ((P.V10_SUMS, REAL_V10_SHA), (P.V11_SUMS, REAL_V11_SHA)):
        p = os.path.join(ROOT, rel)
        if os.path.isfile(p):
            assert P.sha256(p) == want, rel
    # no file v1.1 posted is withheld by v1.2 (it would stay stale at the head of the repository)
    p = os.path.join(ROOT, P.V11_SUMS)
    if os.path.isfile(p):
        v11 = [l.split("  ", 1)[1] for l in open(p, encoding="utf-8").read().splitlines() if l.strip()]
        assert P.V11_WITHHELD <= set(v11)
        assert [w for w in P.WITHHELD if w in v11 and w not in P.V11_WITHHELD] == []


def test_the_real_manifest_fits_the_withheld_map_and_the_scans():
    """The files v1.2 will freeze (prereg/freeze_manifest_v1.2.txt), as far as they exist now: every WITHHELD name is
    one of them, every file with a cluster path or identifier is withheld for the reason its entry gives, and nothing
    else trips a scan. This file and the publisher are posted, so they pass the scans themselves."""
    mpath = os.path.join(ROOT, P.MANIFEST)
    if not os.path.isfile(mpath):
        pytest.skip("no v1.2 manifest in this tree")
    listed = [l.split("#")[0].strip() for l in open(mpath, encoding="utf-8").read().splitlines()]
    listed = [l for l in listed if l]
    assert all(w in listed for w in P.WITHHELD), [w for w in P.WITHHELD if w not in listed]
    assert not any(n in listed for n in P.NEVER_POST) and P.DOC in listed and P.DOC not in P.WITHHELD
    assert "prereg/publish_v12.py" in listed and "tests/test_publish_v12.py" in listed
    hits = []
    for rel in listed:
        p = os.path.join(ROOT, rel)
        if not os.path.isfile(p):
            continue                                        # still being written, or withheld from a public copy
        text = open(p, encoding="utf-8").read()
        if rel in P.WITHHELD:
            has_path = bool(P.PRIVATE_PATH.search(text))
            has_name = any(pat.search(text) for _, pat in P.IDENTIFIER)
            assert has_path or has_name, "%s is withheld but holds no cluster path or identifier" % rel
            assert P.WITHHELD[rel] == (P._PATHS if has_path else P._IDENT), rel
        else:
            hits += P.scan_text(rel, text)
            assert not P.BAD_NAME.search(rel), rel
    assert hits == [], hits[:10]
    for rel in ("prereg/publish_v12.py", "tests/test_publish_v12.py"):
        assert P.scan_text(rel, open(os.path.join(ROOT, rel), encoding="utf-8").read()) == []


def test_stage_builds_the_upload_set_without_contacting_anything(tmp_path, monkeypatch, capsys):
    root, dst = tmp_path / "routeprog", tmp_path / "stage"
    files, listing = make_tree(root)
    no_network(monkeypatch)
    assert P.main(["--stage", str(dst), "--root", str(root)]) == 0
    staged = walk(dst)
    assert staged == sorted(list(POSTED) + [P.SUMS, P.README])
    assert not any(w in staged for w in P.WITHHELD) and not any(n in staged for n in P.NEVER_POST)
    assert P.V11_SUMS not in staged and P.V10_SUMS not in staged
    for rel in POSTED:
        assert open(str(dst / rel), "rb").read() == POSTED[rel]
    assert open(str(dst / P.SUMS), encoding="utf-8").read() == listing          # the listing still carries every hash
    for w in P.WITHHELD:
        assert "%s  %s" % (sha(files[w]), w) in listing
    readme = open(str(dst / P.README), encoding="utf-8").read()
    assert sha(listing.encode()) in readme and "(%d files)" % len(files) in readme and "release `prereg-v1.2`" in readme
    for w, why in P.WITHHELD.items():
        assert "- `%s`: %s" % (w, why) in readme
    for rel in POSTED:
        assert "- `%s`\n" % rel in readme
    assert "updated in place" in readme and "stay available at tag `prereg-v1.1`" in readme
    assert "- `%s` (v1.1 sha256 `%s`)" % (PREFLIGHT, sha(OLD_PREFLIGHT)) in readme
    assert "shasum -a 256 -c --ignore-missing " + P.SUMS in readme and "audit_v2_key.json" in readme
    assert P.scan_text(P.README, readme) == []
    out = capsys.readouterr().out
    assert "staged %d of %d listed files" % (len(POSTED), len(files)) in out and "nothing was contacted" in out
    assert "0 hits" in out and not os.path.exists(str(root / P.RESULT))
    assert P.main(["--dry-run", "--root", str(root)]) == 0                      # the same into a temporary directory
    # a stage directory that already holds something is refused (exit 2) and left alone
    assert P.main(["--stage", str(dst), "--root", str(root)]) == 2 and walk(dst) == staged


def test_nothing_is_published_before_the_freeze_or_with_a_wrong_withheld_name(tmp_path, monkeypatch, capsys):
    no_network(monkeypatch)
    root = tmp_path / "a"
    make_tree(root)
    os.remove(str(root / P.SUMS))
    assert P.main(["--stage", str(tmp_path / "s1"), "--root", str(root)]) == 3
    assert "is not frozen" in capsys.readouterr().err and not os.path.exists(str(tmp_path / "s1"))
    # EVERY WITHHELD name must be in the listing: one that matches nothing would publish the real file under another name
    for n, one in enumerate(sorted(P.WITHHELD)):
        root = tmp_path / ("b%d" % n)
        make_tree(root, drop=[one])
        assert P.main(["--stage", str(tmp_path / "s2"), "--root", str(root)]) == 3
        err = capsys.readouterr().err
        assert "WITHHELD names not in" in err and one in err and not os.path.exists(str(tmp_path / "s2"))
    # the audit key of v1.0, a label file or a key file by another name, a listing or a README of the repository
    for name in ("s0/audit_v2/audit_v2_key.json", "s0/audit_v3/audit_v3_key.json", "s0/audit_v2/labels_v2.json", "ops/tokens.env",
                 "README.md", "README_v1.1.md", P.V10_SUMS):
        root = tmp_path / ("c_" + sha(name.encode())[:6])
        make_tree(root, extra={name: b"{}\n"})
        assert P.main(["--stage", str(tmp_path / "s3"), "--root", str(root)]) == 3, name
        assert not os.path.exists(str(tmp_path / "s3"))
    # a file changed after the freeze: its staged copy no longer has the listed sha256
    root = tmp_path / "d"
    make_tree(root)
    open(str(root / NEWFILE), "ab").write(b"\n")
    assert P.main(["--stage", str(tmp_path / "s4"), "--root", str(root)]) == 3
    assert "changed after the freeze" in capsys.readouterr().err and walk(tmp_path / "s4") == []
    # a listing line that is not `<sha256>  <relative path>`
    root = tmp_path / "e"
    make_tree(root)
    open(str(root / P.SUMS), "a").write("%s  ../outside.txt\n" % ("0" * 64))
    assert P.main(["--stage", str(tmp_path / "s5"), "--root", str(root)]) == 3
    # the tree's own v1.1 listing is missing, or is not the posted one: what v1.2 supersedes cannot be told
    for n, v11 in enumerate((None, V11_LISTING + b"\n")):
        root = tmp_path / ("f%d" % n)
        make_tree(root, v11_listing=v11)
        assert P.main(["--stage", str(tmp_path / "s6"), "--root", str(root)]) == 3
        assert "not the listing posted with v1.1" in capsys.readouterr().err and not os.path.exists(str(tmp_path / "s6"))


@pytest.mark.parametrize("kind,text", [
    ("github token", "tok = '%s'\n" % TOKEN),
    ("huggingface token", "x " + "hf" + "_" + "a" * 34 + "\n"),
    ("private key block", "-----BEGIN " + "OPENSSH PRIVATE KEY-----\n"),
    ("credential assignment", "WANDB_API" + "_KEY = \"" + "0123456789abcdef0123" + "\"\n"),
    ("bearer literal", "Authorization: Bea" + "rer " + "abcdefghijklmnopqrstuvwx\n"),
    ("e-mail address", "contact: %s\n" % ADDRESS),
    ("cluster or home path", "ROOT = '%s'\n" % CLUSTER_PATH),
    ("cluster or home path", "see /Us" + "ers/someone/notes.md\n"),
    ("cluster or home path", "cd /ho" + "me/someone/work\n"),
    ("cluster login name or host alias", "USER = \"%s\"\n" % LOGIN),
    ("cluster login name or host alias", "squeue -u %s -t RUNNING\n" % LOGIN),
    ("cluster login name or host alias", "HOST = \"%syima-vpn\"\n" % LOGIN),
    ("cluster login name or host alias", "qos user_%s is gone\n" % LOGIN),
    ("scheduler account or QoS name", "--account=%s --qos=x\n" % ACCOUNT),
    ("scheduler account or QoS name", "STABLE_QOS = (\"%s_intern\",)\n" % ACCOUNT),
    ("scheduler account or QoS name", "falls to %s_overflow\n" % ACCOUNT),
])
def test_scans_refuse_on_any_hit_name_the_file_and_never_print_the_match(tmp_path, monkeypatch, capsys, kind, text):
    """A file of the listing that is not in WITHHELD and holds a secret, an address, a cluster path or a cluster
    identifier stops the stage; the message names file and line and says the file is not withheld."""
    no_network(monkeypatch)
    root, dst = tmp_path / "routeprog", tmp_path / "stage"
    make_tree(root, extra={"src/rp_extra.py": b"ok = 1\n" + text.encode()})
    assert P.main(["--stage", str(dst), "--root", str(root)]) == 3
    err = capsys.readouterr().err
    assert "pre-publish scan: 1 hit(s), nothing is published" in err and "src/rp_extra.py:2 (%s" % kind in err
    assert "not in WITHHELD" in err
    for secret in (TOKEN, ADDRESS, CLUSTER_PATH, "0123456789abcdef0123", "abcdefghijklmnopqrstuvwx", LOGIN + "yima", ACCOUNT):
        assert secret not in err
    assert walk(dst) == []                                   # a refused set is not left behind


def test_scans_allow_what_the_upload_set_legitimately_holds(tmp_path, monkeypatch):
    no_network(monkeypatch)
    ok = ("Co-Authored-By: X <noreply" + "@" + "anthropic.com>\n" "user 123+name" + "@" + "users.noreply.github.com\n"
          "--signal=B:TERM@180\n" "@pytest.mark.skipif(x)\n" "RP_SHARD_TOKEN_BUDGET='3000000'\nsha256 " + "ab" * 32 + "\n"
          "commit 3b9ade6b673d918079e147ed1b3aac209aff7efa\nHF_DATASETS_CACHE=/tmp/rp_1/hf_datasets\n"
          "https://github.com/%s/route-progress-prereg\nthe preemptible QoS (overflow)\nnode05 and node11\n"
          "%sm, dis%sed\n" % (P.OWNER, ACCOUNT, ACCOUNT))
    assert P.scan_text("x.py", ok) == []
    root, dst = tmp_path / "routeprog", tmp_path / "stage"
    make_tree(root, extra={"src/rp_extra.py": ok.encode()})
    assert P.main(["--stage", str(dst), "--root", str(root)]) == 0
    # the scans see every staged file, a non-text one is refused
    root2 = tmp_path / "r2"
    make_tree(root2, extra={"src/blob.bin": b"\xff\xfe\x00\x01"})
    assert P.main(["--stage", str(tmp_path / "s2"), "--root", str(root2)]) == 3


def test_a_document_with_a_placeholder_or_a_failed_freeze_check_is_never_staged(tmp_path, monkeypatch, capsys, fake_history):
    """v1.2 has no template and no values file: the document must have no '{{' left (the literal '{{...}}' is
    allowed) and `freeze.py --check` with the v1.2 arguments must pass on the tree."""
    no_git = lambda *a, **k: (_ for _ in ()).throw(AssertionError("git touched"))
    monkeypatch.setattr(P, "git", no_git)
    root = tmp_path / "placeholder"
    make_tree(root, extra={P.DOC: b"# prereg v1.2\nok {{...}}\nthe value is {{OP_SMOKE_RATE}}\n"})
    assert P.main(["--stage", str(tmp_path / "s1"), "--root", str(root)]) == 3
    err = capsys.readouterr().err
    assert "placeholder (line(s) [3])" in err and not os.path.exists(str(tmp_path / "s1"))
    assert fake_history == []                                # refused before the freeze check is even asked
    root = tmp_path / "unlisted"
    make_tree(root, drop=[P.DOC])
    assert P.main(["--stage", str(tmp_path / "s2"), "--root", str(root)]) == 3
    assert "does not list " + P.DOC in capsys.readouterr().err
    # the real freeze_check runs prereg/freeze.py of the tree with the v1.2 arguments and shows what it said
    monkeypatch.setattr(P, "freeze_check", REAL_FREEZE_CHECK)
    root = tmp_path / "routeprog"
    make_tree(root)
    fake = ("import json, sys\nprint('FAIL mismatch  rl/rp_preflight.py')\nprint('ARGS ' + json.dumps(sys.argv[1:]))\n"
            "sys.exit(1 if '--check' in sys.argv else 0)\n")
    open(str(root / P.FREEZE), "w").write(fake)
    rc, said = REAL_FREEZE_CHECK(str(root))
    assert rc == 1 and said == "FAIL mismatch  rl/rp_preflight.py"
    open(str(root / P.FREEZE), "w").write(fake.replace("FAIL mismatch", "note"))
    rc, said = REAL_FREEZE_CHECK(str(root))
    args = json.loads(said.split("ARGS ", 1)[1])
    assert args == ["--root", str(root), "--manifest", P.MANIFEST, "--sums", P.SUMS, "--filled", P.DOC, "--template", "", "--check"]
    open(str(root / P.FREEZE), "w").write(fake)
    assert P.main(["--stage", str(tmp_path / "s3"), "--root", str(root)]) == 3
    err = capsys.readouterr().err
    assert "--check` with the v1.2 arguments rc=1" in err and "FAIL mismatch  rl/rp_preflight.py" in err
    assert not os.path.exists(str(tmp_path / "s3"))
    assert P.main(["--publish", "--root", str(root)]) == 3   # the publish path goes through the same gate
    open(str(root / P.FREEZE), "w").write("print('OK: 12 of 12 files verified')\n")
    assert REAL_FREEZE_CHECK(str(root)) == (0, "OK: 12 of 12 files verified")
    assert P.main(["--stage", str(tmp_path / "s3"), "--root", str(root)]) == 0


def test_a_file_v11_posted_cannot_be_withheld_by_v12(tmp_path, monkeypatch, capsys):
    """A superseded file that v1.1 posted and v1.2 would withhold would stay in the repository with its v1.1 content
    as if it were current: refused (exit 3), never left stale silently."""
    no_network(monkeypatch)
    root = tmp_path / "routeprog"
    make_tree(root)
    assert RUNLIB in P.WITHHELD and RUNLIB in P.V11_WITHHELD                # v1.1 withheld it too: nothing is stale
    assert P.main(["--stage", str(tmp_path / "ok"), "--root", str(root)]) == 0
    monkeypatch.setattr(P, "V11_WITHHELD", P.V11_WITHHELD - {RUNLIB})       # as if v1.1 had posted it
    assert P.main(["--stage", str(tmp_path / "s"), "--root", str(root)]) == 3
    err = capsys.readouterr().err
    assert RUNLIB in err and "Make them postable" in err and "handle them explicitly" in err
    assert not os.path.exists(str(tmp_path / "s"))
    assert P.main(["--publish", "--root", str(root)]) == 3
    # the other way round: v1.2 withholds a file that v1.1 posted and that it lists again
    monkeypatch.undo()
    monkeypatch.setattr(P, "V11_SUMS_SHA256", sha(V11_LISTING))
    monkeypatch.setattr(P, "freeze_check", lambda r: (0, ""))
    monkeypatch.setitem(P.WITHHELD, PREFLIGHT, P._PATHS)
    with pytest.raises(P.Refused, match="would stay at the head of the repository") as e:
        P.stage(str(root), str(tmp_path / "s"))
    assert e.value.code == 3 and PREFLIGHT in str(e.value)


# ----------------------------------------------------------------------------------------------
# --publish against a fake API and a local bare repository
# ----------------------------------------------------------------------------------------------
class FakeGitHub:
    def __init__(self, login=P.OWNER, repo=200, release=404, tag=404, v11_tag=200, post=201):
        self.login, self.repo, self.release, self.tag, self.v11_tag, self.post = login, repo, release, tag, v11_tag, post
        self.calls, self.posted = [], None

    def __call__(self, method, path, tok, body=None):
        assert tok == "TEST-CREDENTIAL"
        self.calls.append((method, path))
        base = "/repos/%s/%s" % (P.OWNER, P.REPO)
        if (method, path) == ("GET", "/user"):
            return 200, {"login": self.login, "id": 4242}
        if (method, path) == ("GET", base):
            return self.repo, {"default_branch": "main"}
        if (method, path) == ("GET", base + "/releases/tags/" + P.TAG):
            return self.release, {}
        if (method, path) == ("GET", base + "/git/ref/tags/" + P.TAG):
            return self.tag, {}
        if (method, path) == ("GET", base + "/git/ref/tags/" + P.V11_TAG):
            return self.v11_tag, {}
        if (method, path) == ("POST", base + "/releases"):
            self.posted = body
            if self.post != 201:
                return self.post, {"message": "server error"}
            return 201, {"html_url": "https://example.invalid/release", "created_at": "2026-12-01T00:00:00Z",
                         "published_at": "2026-12-01T00:00:05Z"}
        raise AssertionError("unexpected API call %s %s" % (method, path))


def git(args, cwd):
    return subprocess.run(["git"] + args, cwd=str(cwd), check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          universal_newlines=True).stdout


def commit_all(seed, msg):
    git(["add", "-A"], seed)
    git(["-c", "user.name=t", "-c", "user.email=t" + "@" + "users.noreply.github.com", "commit", "-q", "-m", msg], seed)


def write_files(base, files):
    for rel, data in files.items():
        os.makedirs(os.path.dirname(str(base / rel)), exist_ok=True)
        open(str(base / rel), "wb").write(data)


def remote_with_v11(tmp_path, extra=None, v10_listing=V10_LISTING, v11_listing=V11_LISTING):
    """A bare repository whose main branch holds two commits: v1.0 with its listing, then v1.1 (tag prereg-v1.1) with
    the files v1.1 posted and its listing. Returns (bare, {path: content} at the head)."""
    os.makedirs(str(tmp_path), exist_ok=True)
    seed, bare = tmp_path / "seed", tmp_path / "remote.git"
    os.makedirs(str(seed))
    git(["init", "-q", "-b", "main"], seed)
    v10 = dict(V10_FILES)
    if v10_listing is not None:
        v10[P.V10_SUMS] = v10_listing
    write_files(seed, v10)
    commit_all(seed, "v1.0")
    v11 = dict(V11_POSTED)
    if v11_listing is not None:
        v11[P.V11_SUMS] = v11_listing
    v11.update(extra or {})
    write_files(seed, v11)
    commit_all(seed, "v1.1")
    git(["tag", P.V11_TAG], seed)
    git(["clone", "-q", "--bare", str(seed), str(bare)], tmp_path)
    v10.update(v11)
    return bare, v10


def publish_in(tmp_path, tag, root, bare, api):
    return P.publish(str(root), str(tmp_path / ("stage_" + tag)), tok_fn=lambda: "TEST-CREDENTIAL", api_fn=api,
                     remote_url=str(bare), work=str(tmp_path / ("work_" + tag)))


def show(bare, rev, rel):
    return subprocess.run(["git", "show", "%s:%s" % (rev, rel)], cwd=str(bare), check=True, stdout=subprocess.PIPE).stdout


def test_publish_adds_new_files_and_updates_the_superseded_ones_in_one_commit(tmp_path, capsys):
    root = tmp_path / "routeprog"
    files, listing = make_tree(root)
    bare, old = remote_with_v11(tmp_path)
    before = git(["rev-parse", "main"], bare).strip()
    api = FakeGitHub()
    out = publish_in(tmp_path, "x", root, bare, api)
    head = git(["rev-parse", "main"], bare).strip()
    assert out["commit"] == head and out["parent"] == before and head != before
    assert git(["rev-list", "--count", "main"], bare).strip() == "3"
    tree = sorted(git(["ls-tree", "-r", "--name-only", "main"], bare).split())
    assert tree == sorted(set(old) | set(POSTED) | {P.SUMS, P.README})              # nothing was deleted
    assert not any(w in tree for w in P.WITHHELD)
    # exactly one update: the file v1.1 posted and v1.2 changed. Everything else of v1.0 / v1.1 is byte-identical
    diff = dict(reversed(l.split("\t")) for l in git(["diff", "--name-status", before, head], bare).splitlines())
    assert diff == {PREFLIGHT: "M", P.DOC: "A", NEWFILE: "A", P.SUMS: "A", P.README: "A"}
    assert show(bare, "main", PREFLIGHT) == POSTED[PREFLIGHT]
    assert show(bare, P.V11_TAG, PREFLIGHT) == OLD_PREFLIGHT                        # the v1.1 content stays at its tag
    for rel, data in old.items():
        if rel != PREFLIGHT:
            assert show(bare, "main", rel) == data, rel
    assert show(bare, "main", P.V10_SUMS) == V10_LISTING and show(bare, "main", P.V11_SUMS) == V11_LISTING
    msg = git(["log", "-1", "--format=%B", "main"], bare)
    sums_sha = sha(listing.encode())
    assert "Freeze preregistration v1.2" in msg and sums_sha in msg and P.V10_SUMS_SHA256 in msg and P.V11_SUMS_SHA256 in msg
    assert "noreply" + "@" + "anthropic.com" in msg
    assert git(["log", "-1", "--format=%an <%ae>", "main"], bare).strip() == "%s <4242+%s%susers.noreply.github.com>" % (P.OWNER, P.OWNER, "@")
    # the release: on that commit, its body carries the sha256 of the v1.2 listing
    body = api.posted
    assert body["tag_name"] == "prereg-v1.2" and body["target_commitish"] == head and "v1.2" in body["name"]
    assert "sha256 of %s: %s" % (P.SUMS, sums_sha) in body["body"] and P.V10_SUMS_SHA256 in body["body"]
    assert "updated in place" in body["body"] and "tag prereg-v1.1" in body["body"] and P.V11_SUMS_SHA256 in body["body"]
    # the result file: what the submitter's gate reads (tag, server time, listing hash), written by the script only
    assert out["tag"] == "prereg-v1.2" and out["freeze_sums_v12_sha256"] == sums_sha == P.sha256(str(root / P.SUMS))
    assert out["release_created_at"] == "2026-12-01T00:00:00Z" and out["release_published_at"] == "2026-12-01T00:00:05Z"
    assert out["repo"] == "https://github.com/%s/%s" % (P.OWNER, P.REPO) and out["release_url"] == "https://example.invalid/release"
    assert out["files_listed"] == len(files) and out["files_posted"] == len(POSTED) and out["withheld"] == sorted(P.WITHHELD)
    assert out["updated_in_place"] == [PREFLIGHT] and out["files_added"] == 4
    assert sorted(out) == sorted(["repo", "tag", "commit", "parent", "release_url", "release_created_at", "release_published_at",
                                  "freeze_sums_v12_sha256", "files_listed", "files_posted", "withheld", "files_added",
                                  "updated_in_place"])
    assert json.load(open(str(root / P.RESULT))) == out
    assert "TEST-CREDENTIAL" not in json.dumps(out) and "TEST-CREDENTIAL" not in capsys.readouterr().out
    assert [c for c in api.calls if c[0] == "POST"] == [("POST", "/repos/%s/%s/releases" % (P.OWNER, P.REPO))]


@pytest.mark.parametrize("api_kw,piece", [
    ({"login": "someone-else"}, "the credential is not for"),
    ({"repo": 404}, "goes to the EXISTING repository"),
    ({"release": 200}, "release prereg-v1.2 already exists"),
    ({"tag": 200}, "tag prereg-v1.2 already exists"),
    ({"release": 500}, "cannot be ruled out"),
    ({"v11_tag": 404}, "tag prereg-v1.1 was not found"),
])
def test_publish_refuses_before_any_push_when_the_repository_is_not_as_expected(tmp_path, api_kw, piece):
    root = tmp_path / "routeprog"
    make_tree(root)
    bare, _ = remote_with_v11(tmp_path)
    api = FakeGitHub(**api_kw)
    with pytest.raises(P.Refused, match=piece) as e:
        publish_in(tmp_path, "x", root, bare, api)
    assert e.value.code == 4 and git(["rev-list", "--count", "main"], bare).strip() == "2" and api.posted is None
    assert not os.path.exists(str(root / P.RESULT))


@pytest.mark.parametrize("kw,piece", [
    ({"v10_listing": b"0000  x\n"}, "is not the listing posted with v1.0"),
    ({"v10_listing": None}, "is not the listing posted with v1.0"),
    ({"v11_listing": V11_LISTING + b"\n"}, "is not the listing posted with v1.1"),
    ({"v11_listing": None}, "is not the listing posted with v1.1"),
])
def test_the_repository_must_hold_both_earlier_listings_as_posted(tmp_path, kw, piece):
    root = tmp_path / "routeprog"
    make_tree(root)
    bare, _ = remote_with_v11(tmp_path, **kw)
    api = FakeGitHub()
    with pytest.raises(P.Refused, match=piece) as e:
        publish_in(tmp_path, "x", root, bare, api)
    assert e.value.code == 4 and git(["rev-list", "--count", "main"], bare).strip() == "2" and api.posted is None
    assert not os.path.exists(str(root / P.RESULT))


@pytest.mark.parametrize("extra", [
    {NEWFILE: b'{"engine": "other"}\n'},                     # a NEW path of v1.2 is there already with another content
    {PREFLIGHT: b"print('edited after v1.1')\n"},            # superseded, but the repository copy is not the v1.1 content
    {P.README: b"# some other readme\n"},                    # the readme of v1.2
    {P.SUMS: b"0000  x\n"},                                  # the listing of v1.2
    {P.DOC: b"# an earlier draft\n"},
])
def test_any_other_existing_path_with_another_content_is_refused(tmp_path, extra):
    root = tmp_path / "routeprog"
    make_tree(root)
    bare, _ = remote_with_v11(tmp_path, extra=extra)
    api = FakeGitHub()
    with pytest.raises(P.Refused, match="nothing else is overwritten") as e:
        publish_in(tmp_path, "x", root, bare, api)
    assert e.value.code == 4 and list(extra)[0] in str(e.value) and api.posted is None
    assert git(["rev-list", "--count", "main"], bare).strip() == "2" and not os.path.exists(str(root / P.RESULT))


def test_a_changed_file_that_v11_listed_but_withheld_or_never_listed_is_not_updated(tmp_path, monkeypatch):
    """Only a path that v1.1 POSTED may be updated: one of the v1.1 listing that v1.1 withheld, found in the repository
    all the same, is no v1.1 content anyone posted."""
    root = tmp_path / "routeprog"
    monkeypatch.delitem(P.WITHHELD, RUNLIB)                  # v1.2 makes it postable; v1.1 listed and withheld it
    make_tree(root, extra={RUNLIB: b"runlib of v1.2, postable\n"})
    bare, _ = remote_with_v11(tmp_path / "a", extra={RUNLIB: b"runlib of v1.1\n"})
    with pytest.raises(P.Refused, match="nothing else is overwritten") as e:
        publish_in(tmp_path / "a", "x", root, bare, FakeGitHub())
    assert RUNLIB in str(e.value) and e.value.code == 4
    # absent from the repository (as v1.1 left it), the same file is simply added
    bare, _ = remote_with_v11(tmp_path / "b")
    out = publish_in(tmp_path / "b", "x", root, bare, FakeGitHub())
    assert out["updated_in_place"] == [PREFLIGHT] and RUNLIB in git(["ls-tree", "-r", "--name-only", "main"], bare).split()
    # the same content already there is not a clash and is not committed again
    bare, _ = remote_with_v11(tmp_path / "c", extra={NEWFILE: POSTED[NEWFILE]})
    out = publish_in(tmp_path / "c", "x", root, bare, FakeGitHub())
    assert out["files_added"] == 4 and out["updated_in_place"] == [PREFLIGHT]


def test_a_failed_release_is_reported_and_a_scan_hit_stops_before_the_api(tmp_path):
    root = tmp_path / "routeprog"
    make_tree(root)
    bare, _ = remote_with_v11(tmp_path / "d")
    with pytest.raises(P.Refused, match="was pushed but the release was not created") as e:
        publish_in(tmp_path / "d", "x", root, bare, FakeGitHub(post=500))
    assert git(["rev-parse", "main"], bare).strip() in str(e.value) and e.value.code == 4
    assert "never write that file by hand" in str(e.value) and not os.path.exists(str(root / P.RESULT))
    root2 = tmp_path / "r2"
    make_tree(root2, extra={"src/rp_extra.py": ("x = '%s'\n" % CLUSTER_PATH).encode()})
    bare, _ = remote_with_v11(tmp_path / "e")
    api = FakeGitHub()
    with pytest.raises(P.Refused, match="pre-publish scan") as e:
        publish_in(tmp_path / "e", "x", root2, bare, api)
    assert e.value.code == 3 and api.calls == [] and git(["rev-list", "--count", "main"], bare).strip() == "2"


def test_a_second_run_after_a_failed_release_call_creates_the_release_on_the_pushed_commit(tmp_path):
    """Push done, release call failed -> no result file. The second run must find the pushed commit (with its update
    in place), make no other commit, create the release on it and write the record."""
    root = tmp_path / "routeprog"
    files, listing = make_tree(root)
    bare, _ = remote_with_v11(tmp_path)
    v11_head = git(["rev-parse", "main"], bare).strip()
    with pytest.raises(P.Refused, match="was pushed but the release was not created") as e:
        publish_in(tmp_path, "first", root, bare, FakeGitHub(post=500))
    pushed = git(["rev-parse", "main"], bare).strip()
    assert e.value.code == 4 and pushed in str(e.value) and pushed != v11_head
    assert not os.path.exists(str(root / P.RESULT))
    api = FakeGitHub()
    out = publish_in(tmp_path, "second", root, bare, api)
    assert git(["rev-parse", "main"], bare).strip() == pushed                       # no second commit, nothing pushed
    assert git(["rev-list", "--count", "main"], bare).strip() == "3"
    assert out["commit"] == pushed and out["parent"] == v11_head
    assert api.posted["tag_name"] == P.TAG and api.posted["target_commitish"] == pushed
    sums_sha = sha(listing.encode())
    assert "sha256 of %s: %s" % (P.SUMS, sums_sha) in api.posted["body"] and "parent %s" % v11_head in api.posted["body"]
    rec = json.load(open(str(root / P.RESULT)))
    assert rec == out and rec["tag"] == "prereg-v1.2" and rec["release_created_at"] == "2026-12-01T00:00:00Z"
    assert rec["freeze_sums_v12_sha256"] == sums_sha == P.sha256(str(root / P.SUMS))
    assert rec["files_listed"] == len(files) and rec["files_posted"] == len(POSTED)
    assert rec["updated_in_place"] == [PREFLIGHT] and rec["files_added"] == 4       # the same record as a first run


def push_on_top(tmp_path, bare, files, msg):
    other = tmp_path / ("other_" + sha(msg.encode())[:6])
    git(["clone", "-q", str(bare), str(other)], tmp_path)
    write_files(other, files)
    commit_all(other, msg)
    git(["push", "-q", "origin", "HEAD:main"], other)


def test_nothing_to_commit_is_still_refused_when_the_head_is_not_the_commit_of_this_freeze(tmp_path):
    """The resume is taken only for the commit this script made for this listing, at the head of the branch."""
    root = tmp_path / "routeprog"
    make_tree(root)
    refusal = r"would not be additions of new files plus updates .* \(0 change"
    # (a) someone committed on top of the pushed freeze commit
    bare, _ = remote_with_v11(tmp_path / "a")
    with pytest.raises(P.Refused, match="was pushed but the release was not created"):
        publish_in(tmp_path / "a", "first", root, bare, FakeGitHub(post=500))
    push_on_top(tmp_path / "a", bare, {"NOTE.md": b"later\n"}, "later")
    api = FakeGitHub()
    with pytest.raises(P.Refused, match=refusal) as e:
        publish_in(tmp_path / "a", "second", root, bare, api)
    assert e.value.code == 4 and api.posted is None and not os.path.exists(str(root / P.RESULT))
    # (b) the same files are there, but from a commit that is not this script's commit for this listing
    stage = tmp_path / "b_stage_src"
    P.stage(str(root), str(stage))
    staged = {rel: open(str(stage / rel), "rb").read() for rel in walk(stage)}
    bare, _ = remote_with_v11(tmp_path / "b")
    push_on_top(tmp_path / "b", bare, staged, "by hand")
    api = FakeGitHub()
    with pytest.raises(P.Refused, match=refusal):
        publish_in(tmp_path / "b", "only", root, bare, api)
    assert api.posted is None and git(["rev-list", "--count", "main"], bare).strip() == "3"
    # (c) a commit with the message of this freeze that also changed a file this script may not update
    bare, _ = remote_with_v11(tmp_path / "c", extra={NEWFILE: b'{"engine": "other"}\n'})
    seen = {}
    real = P.pushed_commit_is_this_freeze
    P.pushed_commit_is_this_freeze = lambda clone, st, sup, msg: seen.update(msg=msg) or real(clone, st, sup, msg)
    try:
        with pytest.raises(P.Refused, match=refusal):          # learn the exact message of this freeze
            publish_in(tmp_path / "b", "probe", root, bare.parent.parent / "b" / "remote.git", FakeGitHub())
        push_on_top(tmp_path / "c", bare, staged, seen["msg"])
        api = FakeGitHub()
        with pytest.raises(P.Refused, match=refusal):
            publish_in(tmp_path / "c", "only", root, bare, api)
    finally:
        P.pushed_commit_is_this_freeze = real
    assert api.posted is None and git(["rev-list", "--count", "main"], bare).strip() == "3"
    # (d) a freeze commit of ANOTHER listing at the head: its files clash, nothing is released
    root2 = tmp_path / "routeprog2"
    make_tree(root2, extra={"src/rp_more.py": b"more = 1\n"})
    bare, _ = remote_with_v11(tmp_path / "d")
    with pytest.raises(P.Refused, match="was pushed but the release was not created"):
        publish_in(tmp_path / "d", "first", root2, bare, FakeGitHub(post=500))
    api = FakeGitHub()
    with pytest.raises(P.Refused, match="nothing else is overwritten"):
        publish_in(tmp_path / "d", "second", root, bare, api)
    assert api.posted is None and git(["rev-list", "--count", "main"], bare).strip() == "3"


def test_command_line_has_no_way_to_redirect_a_publish(capsys):
    for bad in (["--publish", "--remote-url", "x"], ["--publish", "--stage", "d"], ["--stage"], []):
        with pytest.raises(SystemExit) as e:
            P.main(bad)
        assert e.value.code == 2
    src = open(os.path.join(ROOT, "prereg", "publish_v12.py")).read()
    assert "force" not in src.lower().replace("fast-forward", "") and "--mirror" not in src
    assert "POST\", \"/user/repos" not in src                 # it never creates a repository
    assert "\"rm\"" not in src and "git rm" not in src and "--delete" not in src     # and never deletes from it
    assert "credential-osxkeychain" in src and "ProxyHandler({})" in src
