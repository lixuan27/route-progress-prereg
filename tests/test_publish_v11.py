"""Tests of prereg/publish_v11.py (ops/v11/Q_TODO.md item 14). Run from routeprog/:

    /usr/bin/python3 -m pytest -q -p no:cacheprovider tests/test_publish_v11.py; echo rc=$?

No test touches the network or the keychain. `--stage` / `--dry-run` are run with token(), api() and git made to
fail the test when called; `publish` is run against a fake GitHub API and a LOCAL bare repository that holds a
"v1.0" commit. Every test works on a temporary tree. The strings that the scans must refuse (a token, an address,
a cluster path) are built at run time, so that this file passes the scans itself: it is part of the upload set.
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
import publish_v11 as P          # noqa: E402
import fill_prereg_v11 as F      # noqa: E402

CLUSTER_PATH = "/public" + "/ho" + "me/someone/project/x.py"
LOGIN, ACCOUNT = "lix" + "uan", "ma" + "yi"               # review_Q PB-1: cluster identifiers, built at run time as well
VALUES_OK = b'{"dry_run": false, "values": {}}\n'
REAL_FILL_CHECK = P.fill_check                              # the autouse fixture below stands in for it
TOKEN = "gh" + "p_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4"
ADDRESS = "some.one" + "@" + "example.org"
POSTED = {
    "prereg/PREREG_v1.1.filled.md": b"# prereg v1.1\n",
    "prereg/v11_opsmoke_values.json": VALUES_OK,
    "src/rp_readout.py": b"print('readout')\n",
    "tests/test_q_package.py": b"def test_x():\n    assert True\n",
}
V10_FILES = {"prereg/PREREG_v1.0.filled.md": b"# prereg v1.0\n", "README.md": b"# v1.0 readme\n"}


def sha(b):
    return hashlib.sha256(b).hexdigest()


@pytest.fixture(autouse=True)
def fill_check_passes(monkeypatch):
    """The temporary trees hold no fill script; `fill_prereg_v11.py --check` is stood in for (review_Q PB-3 has its own
    test, which sets the exit code)."""
    calls = []
    monkeypatch.setattr(P, "fill_check", lambda root: calls.append(root) or 0)
    return calls


def make_tree(root, extra=None, drop=()):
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
    with open(os.path.join(str(root), P.SUMS), "w", encoding="utf-8") as f:
        f.write(listing)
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
def test_stage_builds_the_upload_set_without_contacting_anything(tmp_path, monkeypatch, capsys):
    root, dst = tmp_path / "routeprog", tmp_path / "stage"
    files, listing = make_tree(root)
    no_network(monkeypatch)
    assert P.main(["--stage", str(dst), "--root", str(root)]) == 0
    staged = walk(dst)
    assert staged == sorted(list(POSTED) + [P.SUMS, P.README])
    assert not any(w in staged for w in P.WITHHELD) and not any(n in staged for n in P.NEVER_POST)
    for rel in POSTED:
        assert open(str(dst / rel), "rb").read() == POSTED[rel]
    assert open(str(dst / P.SUMS), encoding="utf-8").read() == listing          # the listing still carries every hash
    for w in P.WITHHELD:
        assert "%s  %s" % (sha(files[w]), w) in listing
    readme = open(str(dst / P.README), encoding="utf-8").read()
    assert sha(listing.encode()) in readme and "(%d files)" % len(files) in readme and "prereg-v1.1" in readme
    for w, why in P.WITHHELD.items():
        assert "- `%s`: %s" % (w, why) in readme
    assert "audit_v2_key.json" in readme and "release `prereg-v1.0`, unchanged" in readme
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
    # a WITHHELD name that matches nothing in the listing would publish the real file under another name
    one = sorted(P.WITHHELD)[0]
    root = tmp_path / "b"
    make_tree(root, drop=[one])
    assert P.main(["--stage", str(tmp_path / "s2"), "--root", str(root)]) == 3
    err = capsys.readouterr().err
    assert "WITHHELD names not in" in err and one in err and not os.path.exists(str(tmp_path / "s2"))
    # the audit key of v1.0, a label file or a key file by another name: never staged
    for name in ("s0/audit_v2/audit_v2_key.json", "s0/audit_v3/audit_v3_key.json", "s0/audit_v2/labels_v2.json", "ops/tokens.env"):
        root = tmp_path / ("c_" + sha(name.encode())[:6])
        make_tree(root, extra={name: b"{}\n"})
        assert P.main(["--stage", str(tmp_path / "s3"), "--root", str(root)]) == 3, name
        assert not os.path.exists(str(tmp_path / "s3"))
    # a file changed after the freeze: its staged copy no longer has the listed sha256
    root = tmp_path / "d"
    make_tree(root)
    open(str(root / "src/rp_readout.py"), "ab").write(b"# later edit\n")
    assert P.main(["--stage", str(tmp_path / "s4"), "--root", str(root)]) == 3
    assert "changed after the freeze" in capsys.readouterr().err and walk(tmp_path / "s4") == []
    # a listing line that is not `<sha256>  <relative path>`
    root = tmp_path / "e"
    make_tree(root)
    open(str(root / P.SUMS), "a").write("%s  ../outside.txt\n" % ("0" * 64))
    assert P.main(["--stage", str(tmp_path / "s5"), "--root", str(root)]) == 3


@pytest.mark.parametrize("kind,text", [
    ("github token", "tok = '%s'\n" % TOKEN),
    ("huggingface token", "x " + "hf" + "_" + "a" * 34 + "\n"),
    ("private key block", "-----BEGIN " + "OPENSSH PRIVATE KEY-----\n"),
    ("credential assignment", "WANDB_API" + "_KEY = \"" + "0123456789abcdef0123" + "\"\n"),
    ("bearer literal", "Authorization: Bea" + "rer " + "abcdefghijklmnopqrstuvwx\n"),
    ("e-mail address", "contact: %s\n" % ADDRESS),
    ("cluster or home path", "ROOT = '%s'\n" % CLUSTER_PATH),
    ("cluster or home path", "see /Us" + "ers/someone/notes.md\n"),
])
def test_scans_refuse_on_any_hit_and_never_print_the_match(tmp_path, monkeypatch, capsys, kind, text):
    no_network(monkeypatch)
    root, dst = tmp_path / "routeprog", tmp_path / "stage"
    make_tree(root, extra={"src/rp_extra.py": b"ok = 1\n" + text.encode()})
    assert P.main(["--stage", str(dst), "--root", str(root)]) == 3
    err = capsys.readouterr().err
    assert "pre-publish scan: 1 hit(s), nothing is published" in err and "src/rp_extra.py:2 (%s" % kind in err
    for secret in (TOKEN, ADDRESS, CLUSTER_PATH, "0123456789abcdef0123", "abcdefghijklmnopqrstuvwx"):
        assert secret not in err
    assert walk(dst) == []                                   # a refused set is not left behind


@pytest.mark.parametrize("kind,text", [
    ("cluster login name or host alias", "USER = \"%s\"\n" % LOGIN),
    ("cluster login name or host alias", "squeue -u %s -t RUNNING\n" % LOGIN),
    ("cluster login name or host alias", "HOST = \"%syima-vpn\"\n" % LOGIN),
    ("cluster login name or host alias", "qos user_%s is gone\n" % LOGIN),
    ("scheduler account or QoS name", "--account=%s --qos=x\n" % ACCOUNT),
    ("scheduler account or QoS name", "STABLE_QOS = (\"%s_intern\",)\n" % ACCOUNT),
    ("scheduler account or QoS name", "falls to %s_overflow\n" % ACCOUNT),
])
def test_identifier_scan_refuses_cluster_names(tmp_path, monkeypatch, capsys, kind, text):
    """review_Q PB-1: the upload set of v1.1 would have posted the cluster login name, the host alias and the
    scheduler account / QoS names for the first time (v1.0 posted none); no scan looked for them."""
    no_network(monkeypatch)
    root, dst = tmp_path / "routeprog", tmp_path / "stage"
    make_tree(root, extra={"src/rp_extra.py": b"ok = 1\n" + text.encode()})
    assert P.main(["--stage", str(dst), "--root", str(root)]) == 3
    err = capsys.readouterr().err
    assert "pre-publish scan: 1 hit(s), nothing is published" in err and "src/rp_extra.py:2 (%s" % kind in err
    assert LOGIN not in err and ACCOUNT not in err and walk(dst) == []


def test_identifier_scan_allows_the_public_account_and_ordinary_words():
    ok = ("https://github.com/%s27/route-progress-prereg\nOWNER = \"%s27\"\nthe preemptible QoS (overflow)\n"
          "an overflow of the counter\nnode05 and node11\n%sm, dis%sed\n" % (LOGIN, LOGIN, ACCOUNT, ACCOUNT))
    assert P.scan_text("x.py", ok) == []


def test_a_tree_frozen_from_dummy_values_is_never_staged(tmp_path, monkeypatch, capsys, fill_check_passes):
    """review_Q PB-3: the rehearsal freezes a copy filled from dummy values ("dry_run": true). The frozen freeze.py
    cannot tell; the publisher must, before it stages anything."""
    no_network(monkeypatch)
    for n, (values, why) in enumerate(((b'{"dry_run": true, "values": {}}\n', "filled from dummy values"),
                                       (b'{"values": {}}\n', "filled from dummy values"),
                                       (b'{"dry_run": "false"}\n', "filled from dummy values"),
                                       (b'not json\n', "cannot be read"))):
        root, dst = tmp_path / ("r%d" % n), tmp_path / ("s%d" % n)
        make_tree(root, extra={P.VALUES: values})
        assert P.main(["--stage", str(dst), "--root", str(root)]) == 3
        assert why in capsys.readouterr().err and not os.path.exists(str(dst))
    assert fill_check_passes == []                           # refused before the fill check is even asked
    root = tmp_path / "unlisted"
    make_tree(root, drop=[P.VALUES])
    assert P.main(["--stage", str(tmp_path / "s_unlisted"), "--root", str(root)]) == 3
    assert "does not list " + P.VALUES in capsys.readouterr().err
    # the values say they are real, but the filled document is not the template filled with them
    root = tmp_path / "stale"
    make_tree(root)
    monkeypatch.setattr(P, "fill_check", lambda r: 1)
    assert P.main(["--stage", str(tmp_path / "s_stale"), "--root", str(root)]) == 3
    assert "--check` rc=1" in capsys.readouterr().err and not os.path.exists(str(tmp_path / "s_stale"))
    monkeypatch.setattr(P, "fill_check", lambda r: 0)
    assert P.main(["--stage", str(tmp_path / "s_ok"), "--root", str(root)]) == 0
    # the publish path goes through the same gate: nothing is contacted for a dummy tree
    root = tmp_path / "dummy_publish"
    make_tree(root, extra={P.VALUES: b'{"dry_run": true}\n'})
    assert P.main(["--publish", "--root", str(root)]) == 3


def test_scans_allow_what_the_upload_set_legitimately_holds(tmp_path, monkeypatch):
    no_network(monkeypatch)
    ok = ("Co-Authored-By: X <noreply" + "@" + "anthropic.com>\n" "user 123+name" + "@" + "users.noreply.github.com\n"
          "--signal=B:TERM@180\n" "@pytest.mark.skipif(x)\n" "RP_SHARD_TOKEN_BUDGET='3000000'\nsha256 " + "ab" * 32 + "\n"
          "commit 3b9ade6b673d918079e147ed1b3aac209aff7efa\nHF_DATASETS_CACHE=/tmp/rp_1/hf_datasets\n")
    assert P.scan_text("x.py", ok) == []
    root, dst = tmp_path / "routeprog", tmp_path / "stage"
    make_tree(root, extra={"src/rp_extra.py": ok.encode()})
    assert P.main(["--stage", str(dst), "--root", str(root)]) == 0
    # the scans see every staged file, a non-text one is refused
    root2 = tmp_path / "r2"
    make_tree(root2, extra={"src/blob.bin": b"\xff\xfe\x00\x01"})
    assert P.main(["--stage", str(tmp_path / "s2"), "--root", str(root2)]) == 3


def test_the_real_upload_set_passes_the_scans_and_the_withheld_map_fits_the_manifest():
    """The files v1.1 will freeze (prereg/fill_prereg_v11.py FILES), as they are now: every WITHHELD name is one of
    them, every file with a cluster path is withheld, and nothing else trips a scan."""
    assert all(w in F.FILES for w in P.WITHHELD), [w for w in P.WITHHELD if w not in F.FILES]
    assert "s0/gnull/gnull_symbolic.json" in P.WITHHELD and "s0/gnull/gnull_gsm8k_test.json" not in P.WITHHELD
    assert P.NEVER_POST == ("s0/audit_v2/audit_v2_key.json",) and not any(n in F.FILES for n in P.NEVER_POST)
    hits, withheld_with_path, withheld_with_name = [], [], []
    for rel in F.FILES:
        p = os.path.join(ROOT, rel)
        if not os.path.isfile(p):
            continue
        text = open(p, encoding="utf-8").read()
        if rel in P.WITHHELD:
            withheld_with_path.append(rel) if P.PRIVATE_PATH.search(text) else None
            withheld_with_name.append(rel) if any(pat.search(text) for _, pat in P.IDENTIFIER) else None
        else:
            hits += P.scan_text(rel, text)
            assert not P.BAD_NAME.search(rel), rel
    assert hits == [], hits[:10]
    # every withheld file is withheld for the reason its entry gives: a cluster path, or (review_Q PB-1) a cluster
    # identifier -- the submitter and the two test files that carry the login name, the host alias, the account and QoS
    by_ident = sorted(w for w, why in P.WITHHELD.items() if why == P._IDENT)
    assert by_ident == ["cluster/rp_g0_submit.py", "tests/test_o_package.py", "tests/test_p_package.py"]
    assert all(w in withheld_with_name and w not in withheld_with_path for w in by_ident)
    assert sorted(withheld_with_path) == sorted(w for w, why in P.WITHHELD.items() if why == P._PATHS)
    assert len(P.WITHHELD) == 15 and [w for w, why in P.WITHHELD.items() if why == P._LICENCE] == ["s0/gnull/gnull_symbolic.json"]
    assert P.scan_text("prereg/publish_v11.py", open(os.path.join(ROOT, "prereg", "publish_v11.py")).read()) == []
    assert (P.OWNER, P.REPO, P.TAG, P.SUMS) == ("lixuan27", "route-progress-prereg", "prereg-v1.1", "prereg/FREEZE_SHA256SUMS_v1.1")
    # the v1.0 listing the repository must still hold is the one of this tree (frozen, posted)
    assert P.sha256(os.path.join(ROOT, P.V10_SUMS)) == P.V10_SUMS_SHA256


# ----------------------------------------------------------------------------------------------
# --publish against a fake API and a local bare repository
# ----------------------------------------------------------------------------------------------
class FakeGitHub:
    def __init__(self, login=P.OWNER, repo=200, release=404, tag=404, post=201):
        self.login, self.repo, self.release, self.tag, self.post = login, repo, release, tag, post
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


def remote_with_v10(tmp_path, extra=None, v10_listing=None):
    """A bare repository whose main branch holds one commit: v1.0 with its real, posted listing."""
    seed, bare = tmp_path / "seed", tmp_path / "remote.git"
    os.makedirs(str(seed / "prereg"))
    files = dict(V10_FILES)
    files[P.V10_SUMS] = open(os.path.join(ROOT, P.V10_SUMS), "rb").read() if v10_listing is None else v10_listing
    files.update(extra or {})
    for rel, data in files.items():
        os.makedirs(os.path.dirname(str(seed / rel)), exist_ok=True)
        open(str(seed / rel), "wb").write(data)
    git(["init", "-q", "-b", "main"], seed)
    git(["add", "-A"], seed)
    git(["-c", "user.name=t", "-c", "user.email=t" + "@" + "users.noreply.github.com", "commit", "-q", "-m", "v1.0"], seed)
    git(["clone", "-q", "--bare", str(seed), str(bare)], tmp_path)
    return bare, files


def run_publish(tmp_path, root, bare, api):
    return P.publish(str(root), str(tmp_path / "stage"), tok_fn=lambda: "TEST-CREDENTIAL", api_fn=api, remote_url=str(bare),
                     work=str(tmp_path / "work"))


def test_publish_adds_one_commit_to_the_existing_repository_and_creates_the_release(tmp_path, capsys):
    root = tmp_path / "routeprog"
    files, listing = make_tree(root)
    bare, v10 = remote_with_v10(tmp_path)
    before = git(["rev-parse", "main"], bare).strip()
    api = FakeGitHub()
    out = run_publish(tmp_path, root, bare, api)
    head = git(["rev-parse", "main"], bare).strip()
    assert out["commit"] == head and out["parent"] == before and head != before
    assert git(["rev-list", "--count", "main"], bare).strip() == "2"
    tree = sorted(git(["ls-tree", "-r", "--name-only", "main"], bare).split())
    assert tree == sorted(list(v10) + list(POSTED) + [P.SUMS, P.README])            # v1.0 files + the v1.1 upload set
    assert not any(w in tree for w in P.WITHHELD)
    for rel, data in v10.items():                                                   # nothing of v1.0 changed
        assert git(["show", "main:" + rel], bare).encode() == data, rel
    assert git(["diff", "--name-status", before, head], bare).split()[::2] == ["A"] * (len(POSTED) + 2)
    msg = git(["log", "-1", "--format=%B", "main"], bare)
    sums_sha = sha(listing.encode())
    assert "Freeze preregistration v1.1" in msg and sums_sha in msg and P.V10_SUMS_SHA256 in msg
    assert git(["log", "-1", "--format=%an <%ae>", "main"], bare).strip() == "%s <4242+%s%susers.noreply.github.com>" % (P.OWNER, P.OWNER, "@")
    # the release: on that commit, its body carries the sha256 of the v1.1 listing
    body = api.posted
    assert body["tag_name"] == "prereg-v1.1" and body["target_commitish"] == head
    assert "sha256 of %s: %s" % (P.SUMS, sums_sha) in body["body"] and P.V10_SUMS_SHA256 in body["body"]
    assert out["freeze_sums_v11_sha256"] == sums_sha and out["release_created_at"] == "2026-12-01T00:00:00Z"
    assert out["files_listed"] == len(files) and out["files_posted"] == len(POSTED) and out["withheld"] == sorted(P.WITHHELD)
    assert json.load(open(str(root / P.RESULT))) == out
    assert "TEST-CREDENTIAL" not in json.dumps(out) and "TEST-CREDENTIAL" not in capsys.readouterr().out
    assert [c for c in api.calls if c[0] == "POST"] == [("POST", "/repos/%s/%s/releases" % (P.OWNER, P.REPO))]


@pytest.mark.parametrize("api_kw,piece", [
    ({"login": "someone-else"}, "the credential is not for"),
    ({"repo": 404}, "goes to the EXISTING repository"),
    ({"release": 200}, "release prereg-v1.1 already exists"),
    ({"tag": 200}, "tag prereg-v1.1 already exists"),
    ({"release": 500}, "cannot be ruled out"),
])
def test_publish_refuses_before_any_push_when_the_repository_is_not_as_expected(tmp_path, api_kw, piece):
    root = tmp_path / "routeprog"
    make_tree(root)
    bare, _ = remote_with_v10(tmp_path)
    api = FakeGitHub(**api_kw)
    with pytest.raises(P.Refused, match=piece) as e:
        run_publish(tmp_path, root, bare, api)
    assert e.value.code == 4 and git(["rev-list", "--count", "main"], bare).strip() == "1" and api.posted is None
    assert not os.path.exists(str(root / P.RESULT))


def test_publish_never_overwrites_v10_and_reports_a_failed_release(tmp_path):
    root = tmp_path / "routeprog"
    make_tree(root)
    # the repository's v1.0 listing is not the posted one
    bare, _ = remote_with_v10(tmp_path / "a", v10_listing=b"0000  x\n")
    with pytest.raises(P.Refused, match="is not the listing posted with v1.0"):
        run_publish(tmp_path / "a", root, bare, FakeGitHub())
    assert git(["rev-list", "--count", "main"], bare).strip() == "1"
    # a path of v1.1 already exists there with another content
    bare, _ = remote_with_v10(tmp_path / "b", extra={"src/rp_readout.py": b"print('other')\n"})
    with pytest.raises(P.Refused, match="v1.0 is never overwritten") as e:
        run_publish(tmp_path / "b", root, bare, FakeGitHub())
    assert "src/rp_readout.py" in str(e.value) and git(["rev-list", "--count", "main"], bare).strip() == "1"
    # the same content already there is not a clash; the commit still only adds
    bare, _ = remote_with_v10(tmp_path / "c", extra={"src/rp_readout.py": POSTED["src/rp_readout.py"]})
    out = run_publish(tmp_path / "c", root, bare, FakeGitHub())
    assert out["commit"] == git(["rev-parse", "main"], bare).strip()
    # the push went through and the release call failed: said plainly, with the commit to release by hand
    bare, _ = remote_with_v10(tmp_path / "d")
    with pytest.raises(P.Refused, match="was pushed but the release was not created") as e:
        run_publish(tmp_path / "d", root, bare, FakeGitHub(post=500))
    assert git(["rev-parse", "main"], bare).strip() in str(e.value) and e.value.code == 4
    assert "never write that file by hand" in str(e.value)
    # a scan hit stops everything before the API is asked
    root2 = tmp_path / "r2"
    make_tree(root2, extra={"src/rp_extra.py": ("x = '%s'\n" % CLUSTER_PATH).encode()})
    bare, _ = remote_with_v10(tmp_path / "e")
    api = FakeGitHub()
    with pytest.raises(P.Refused, match="pre-publish scan"):
        run_publish(tmp_path / "e", root2, bare, api)
    assert api.calls == [] and git(["rev-list", "--count", "main"], bare).strip() == "1"


def publish_in(tmp_path, tag, root, bare, api):
    return P.publish(str(root), str(tmp_path / ("stage_" + tag)), tok_fn=lambda: "TEST-CREDENTIAL", api_fn=api,
                     remote_url=str(bare), work=str(tmp_path / ("work_" + tag)))


@pytest.mark.parametrize("already_in_v10", [False, True])
def test_a_second_run_after_a_failed_release_call_creates_the_release_on_the_pushed_commit(tmp_path, already_in_v10):
    """Final review F2: push done, release call failed -> no result file, and the next run found "0 change(s)" and
    refused for good, so the record the submitter's gate needs could only have been typed by hand. The second run
    must find the pushed commit, make no other commit, create the release on it and write the record."""
    root = tmp_path / "routeprog"
    files, listing = make_tree(root)
    bare, _ = remote_with_v10(tmp_path, extra={"src/rp_readout.py": POSTED["src/rp_readout.py"]} if already_in_v10 else None)
    v10_head = git(["rev-parse", "main"], bare).strip()
    with pytest.raises(P.Refused, match="was pushed but the release was not created") as e:
        publish_in(tmp_path, "first", root, bare, FakeGitHub(post=500))
    pushed = git(["rev-parse", "main"], bare).strip()
    assert e.value.code == 4 and pushed in str(e.value) and pushed != v10_head
    assert not os.path.exists(str(root / P.RESULT))
    api = FakeGitHub()
    out = publish_in(tmp_path, "second", root, bare, api)
    assert git(["rev-parse", "main"], bare).strip() == pushed                       # no second commit, nothing pushed
    assert git(["rev-list", "--count", "main"], bare).strip() == "2"
    assert out["commit"] == pushed and out["parent"] == v10_head
    assert api.posted["tag_name"] == P.TAG and api.posted["target_commitish"] == pushed
    sums_sha = sha(listing.encode())
    assert "sha256 of %s: %s" % (P.SUMS, sums_sha) in api.posted["body"] and "parent %s" % v10_head in api.posted["body"]
    # the record the submitter's gate reads (cluster/rp_g0_submit.py prereg_v11_gate): tag, server time, listing hash
    rec = json.load(open(str(root / P.RESULT)))
    assert rec == out and rec["tag"] == "prereg-v1.1" and rec["release_created_at"] == "2026-12-01T00:00:00Z"
    assert rec["freeze_sums_v11_sha256"] == sums_sha == P.sha256(str(root / P.SUMS))
    assert rec["files_listed"] == len(files) and rec["files_posted"] == len(POSTED)


def test_nothing_to_commit_is_still_refused_when_the_head_is_not_the_commit_of_this_freeze(tmp_path):
    """The resume of F2 is taken only for the commit this script made for this listing, at the head of the branch."""
    root = tmp_path / "routeprog"
    make_tree(root)
    # (a) someone committed on top of the pushed freeze commit
    bare, _ = remote_with_v10(tmp_path / "a")
    with pytest.raises(P.Refused, match="was pushed but the release was not created"):
        publish_in(tmp_path / "a", "first", root, bare, FakeGitHub(post=500))
    other = tmp_path / "a" / "other"
    git(["clone", "-q", str(bare), str(other)], tmp_path / "a")
    open(str(other / "NOTE.md"), "w").write("later\n")
    git(["add", "-A"], other)
    git(["-c", "user.name=t", "-c", "user.email=t" + "@" + "users.noreply.github.com", "commit", "-q", "-m", "later"], other)
    git(["push", "-q", "origin", "HEAD:main"], other)
    api = FakeGitHub()
    with pytest.raises(P.Refused, match=r"would not be a pure addition of files \(0 change") as e:
        publish_in(tmp_path / "a", "second", root, bare, api)
    assert e.value.code == 4 and api.posted is None and not os.path.exists(str(root / P.RESULT))
    # (b) the same files are there, but from a commit that is not this script's commit for this listing
    stage = tmp_path / "b_stage_src"
    P.stage(str(root), str(stage))
    staged = {rel: open(str(stage / rel), "rb").read() for rel in walk(stage)}
    bare, _ = remote_with_v10(tmp_path / "b", extra=staged)
    api = FakeGitHub()
    with pytest.raises(P.Refused, match=r"would not be a pure addition of files \(0 change"):
        publish_in(tmp_path / "b", "only", root, bare, api)
    assert api.posted is None and git(["rev-list", "--count", "main"], bare).strip() == "1"
    # (c) a freeze commit of ANOTHER listing at the head: its files clash, nothing is released
    root2 = tmp_path / "routeprog2"
    make_tree(root2, extra={"src/rp_more.py": b"more = 1\n"})
    bare, _ = remote_with_v10(tmp_path / "c")
    with pytest.raises(P.Refused, match="was pushed but the release was not created"):
        publish_in(tmp_path / "c", "first", root2, bare, FakeGitHub(post=500))
    api = FakeGitHub()
    with pytest.raises(P.Refused, match="v1.0 is never overwritten"):
        publish_in(tmp_path / "c", "second", root, bare, api)
    assert api.posted is None and git(["rev-list", "--count", "main"], bare).strip() == "2"


def test_a_failed_fill_check_says_what_the_fill_script_said(tmp_path, monkeypatch, capsys):
    """Final review F3: `fill_prereg_v11.py --check` also fails when the runbook, which is not frozen, changed after
    the fill; the refusal blamed the filled document and hid the reason. The fill script's own words are shown."""
    no_git = lambda *a, **k: (_ for _ in ()).throw(AssertionError("git touched"))
    monkeypatch.setattr(P, "git", no_git)
    monkeypatch.setattr(P, "fill_check", REAL_FILL_CHECK)
    root = tmp_path / "routeprog"
    make_tree(root)
    fake = ("import sys\nprint('REFUSED:')\nprint('\"source.runbook_sha256\" is X but the runbook is now Y')\n"
            "sys.exit(1 if '--check' in sys.argv else 0)\n")
    open(str(root / P.FILL), "w").write(fake)
    assert REAL_FILL_CHECK(str(root)) == (1, 'REFUSED: / "source.runbook_sha256" is X but the runbook is now Y')
    assert P.main(["--stage", str(tmp_path / "s"), "--root", str(root)]) == 3
    err = capsys.readouterr().err
    assert "--check` rc=1" in err and "source.runbook_sha256" in err and "byte-identical" in err
    assert not os.path.exists(str(tmp_path / "s"))
    open(str(root / P.FILL), "w").write("print('OK: the filled file is the current fill')\n")
    assert REAL_FILL_CHECK(str(root)) == (0, "OK: the filled file is the current fill")
    assert P.main(["--stage", str(tmp_path / "s"), "--root", str(root)]) == 0


def test_command_line_has_no_way_to_redirect_a_publish(capsys):
    for bad in (["--publish", "--remote-url", "x"], ["--publish", "--stage", "d"], ["--stage"], []):
        with pytest.raises(SystemExit) as e:
            P.main(bad)
        assert e.value.code == 2
    src = open(os.path.join(ROOT, "prereg", "publish_v11.py")).read()
    assert "force" not in src.lower().replace("fast-forward", "") and "--mirror" not in src
    assert "publish_github" in src and "POST\", \"/user/repos" not in src          # it never creates a repository
