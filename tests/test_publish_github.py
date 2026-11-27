"""Tests of prereg/publish_github.py. Run from routeprog/:
    /usr/bin/python3 -m pytest -q tests/test_publish_github.py

No test touches the network or the keychain: token() and api() are monkeypatched (to a fake
GitHub, or to functions that fail the test when called). Every test works on a temporary tree.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "prereg"))
import publish_github as P  # noqa: E402

PUBLISH_PY = os.path.join(ROOT, "prereg", "publish_github.py")
KEY = "s0/audit_v2/audit_v2_key.json"
FILES = {
    "prereg/PREREG_v1.0.filled.md": b"# prereg\n",
    "src/rp_cert.py": b"print('cert')\n",
    "s0/audit_v2/audit_v2_items.json": b"[1, 2]\n",
    KEY: b'{"secret": "certificate output"}\n',
}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def make_tree(root, files=FILES):
    for rel, data in files.items():
        p = os.path.join(str(root), rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(data)
    listing = "".join("%s  %s\n" % (sha(files[rel]), rel) for rel in sorted(files))
    with open(os.path.join(str(root), "prereg", "FREEZE_SHA256SUMS"), "w", encoding="utf-8") as f:
        f.write(listing)
    return listing


def walk(d):
    out = []
    for base, _, names in os.walk(str(d)):
        out += [os.path.relpath(os.path.join(base, n), str(d)).replace(os.sep, "/") for n in names]
    return sorted(out)


def no_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network or keychain touched")
    monkeypatch.setattr(P, "token", boom)
    monkeypatch.setattr(P, "api", boom)
    monkeypatch.setattr(P.subprocess, "run", boom)


# ----------------------------------------------------------------------------------------------
# --dry-run
# ----------------------------------------------------------------------------------------------

def test_real_withheld_names_the_audit_key():
    assert KEY in P.WITHHELD


def test_dry_run_stages_without_the_withheld_key(tmp_path, monkeypatch, capsys):
    root, dst = tmp_path / "routeprog", tmp_path / "stage"
    listing = make_tree(root)
    dst.mkdir()
    monkeypatch.setattr(P, "ROOT", str(root))
    no_network(monkeypatch)
    assert P.main(["--dry-run", "--stage-dir", str(dst)]) == 0
    staged = walk(dst)
    assert KEY not in staged
    assert not any("key" in os.path.basename(f) for f in staged)
    assert staged == sorted([f for f in FILES if f != KEY] + ["prereg/FREEZE_SHA256SUMS", "README.md"])
    for rel in staged:
        if rel in FILES:
            assert open(str(dst / rel), "rb").read() == FILES[rel]
    # the listing is posted unchanged and still carries the withheld file's hash
    assert open(str(dst / "prereg/FREEZE_SHA256SUMS"), encoding="utf-8").read() == listing
    assert "%s  %s" % (sha(FILES[KEY]), KEY) in listing
    readme = open(str(dst / "README.md"), encoding="utf-8").read()
    later = readme.split("## Files listed in FREEZE_SHA256SUMS but posted later", 1)[1]
    assert "- `%s`: %s" % (KEY, P.WITHHELD[KEY]) in later
    assert "- none" not in later
    assert sha(listing.encode("utf-8")) in readme
    assert "(%d files)" % len(FILES) in readme
    out = capsys.readouterr().out
    assert "staged %d of %d listed files" % (len(FILES) - 1, len(FILES)) in out
    assert not os.path.exists(str(root / "prereg" / "publish_result.json"))


def test_withheld_name_missing_from_listing_exits_nonzero(tmp_path, monkeypatch):
    root, dst = tmp_path / "routeprog", tmp_path / "stage"
    make_tree(root, {k: v for k, v in FILES.items() if k != KEY})
    dst.mkdir()
    monkeypatch.setattr(P, "ROOT", str(root))
    no_network(monkeypatch)
    with pytest.raises(SystemExit) as e:
        P.main(["--dry-run", "--stage-dir", str(dst)])
    assert e.value.code not in (0, None)
    assert "WITHHELD names not in FREEZE_SHA256SUMS" in str(e.value.code) and KEY in str(e.value.code)
    assert walk(dst) == []                      # nothing was staged before the refusal


def test_withheld_name_missing_exit_code_of_the_script(tmp_path):
    """The same refusal through the command line: a copy of the script inside a fake tree (its
    ROOT is then the fake tree); --dry-run makes no network call."""
    root, dst = tmp_path / "routeprog", tmp_path / "stage"
    make_tree(root, {k: v for k, v in FILES.items() if k != KEY})
    dst.mkdir()
    shutil.copy2(PUBLISH_PY, str(root / "prereg" / "publish_github.py"))
    cmd = [sys.executable, "-I", str(root / "prereg" / "publish_github.py"), "--dry-run",
           "--stage-dir", str(dst)]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    assert r.returncode != 0 and "WITHHELD names not in FREEZE_SHA256SUMS" in r.stdout
    assert walk(dst) == []
    make_tree(root)                             # with the key listed the same command stages
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    assert r.returncode == 0, r.stdout
    assert KEY not in walk(dst) and "README.md" in walk(dst)


def test_renamed_key_file_trips_the_assert(tmp_path, monkeypatch):
    """A second audit key file that WITHHELD does not name must not be staged."""
    files = dict(FILES)
    files["s0/audit_v3/audit_v3_key.json"] = b"{}\n"
    root, dst = tmp_path / "routeprog", tmp_path / "stage"
    make_tree(root, files)
    dst.mkdir()
    monkeypatch.setattr(P, "ROOT", str(root))
    no_network(monkeypatch)
    with pytest.raises(AssertionError):
        P.main(["--dry-run", "--stage-dir", str(dst)])
    assert walk(dst) == []


# ----------------------------------------------------------------------------------------------
# --release
# ----------------------------------------------------------------------------------------------

class FakeGitHub:
    def __init__(self, repo=True, releases=(), tags=(), login=None):
        self.repo, self.releases, self.tags = repo, set(releases), set(tags)
        self.login = P.OWNER if login is None else login
        self.calls = []
        self.base = "/repos/%s/%s" % (P.OWNER, P.REPO)

    def __call__(self, method, path, tok, body=None):
        assert tok == "fake-token"
        self.calls.append((method, path, body))
        if (method, path) == ("GET", "/user"):
            return 200, {"login": self.login, "id": 1}
        if not self.repo:
            return 404, {"message": "Not Found"}
        if (method, path) == ("GET", self.base):
            return 200, {"default_branch": "main"}
        if method == "GET" and path.startswith(self.base + "/releases/tags/"):
            return (200, {}) if path.rsplit("/", 1)[1] in self.releases else (404, {})
        if method == "GET" and path.startswith(self.base + "/git/ref/tags/"):
            return (200, {}) if path.rsplit("/", 1)[1] in self.tags else (404, {})
        if (method, path) == ("GET", self.base + "/branches/main"):
            return 200, {"commit": {"sha": "c" * 40}}
        if (method, path) == ("POST", self.base + "/releases"):
            return 201, {"html_url": "https://example.invalid/r", "created_at": "2026-11-28T01:02:03Z",
                         "published_at": "2026-11-28T01:02:04Z"}
        raise AssertionError("unexpected call %s %s" % (method, path))

    def posts(self):
        return [c for c in self.calls if c[0] != "GET"]


@pytest.fixture
def gh(monkeypatch, tmp_path):
    monkeypatch.setattr(P, "ROOT", str(tmp_path / "routeprog"))
    os.makedirs(str(tmp_path / "routeprog"))
    monkeypatch.setattr(P, "token", lambda: "fake-token")

    def install(**kw):
        fake = FakeGitHub(**kw)
        monkeypatch.setattr(P, "api", fake)
        return fake
    return install


def labels(tmp_path):
    p = tmp_path / "routeprog" / "s0" / "audit_v2" / "labels.json"
    os.makedirs(str(p.parent), exist_ok=True)
    p.write_bytes(b'{"labels": [0, 1, 1]}\n')
    return p


def test_release_posts_hash_not_file(gh, tmp_path, capsys):
    fake = gh()
    p = labels(tmp_path)
    assert P.main(["--release", "audit-v2-labels", "--file", str(p), "--note", "blind labels"]) == 0
    posts = fake.posts()
    assert len(posts) == 1                      # one release; no upload, no push, no repo creation
    method, path, body = posts[0]
    assert (method, path) == ("POST", fake.base + "/releases")
    assert body["tag_name"] == "audit-v2-labels" and body["target_commitish"] == "c" * 40
    assert sha(p.read_bytes()) in body["body"] and "blind labels" in body["body"]
    assert "s0/audit_v2/labels.json" in body["body"]
    assert str(tmp_path) not in json.dumps(body)        # no local absolute path leaves the machine
    assert p.read_bytes().decode() .strip() not in json.dumps(body)   # content is not posted
    assert not any("upload" in c[1] or "/contents/" in c[1] for c in fake.calls)
    out = capsys.readouterr().out
    assert "release created_at 2026-11-28T01:02:03Z" in out
    assert "fake-token" not in out
    assert not os.path.exists(str(tmp_path / "routeprog" / "prereg" / "publish_result.json"))


def test_release_file_outside_root_shows_basename_only(gh, tmp_path):
    fake = gh()
    p = tmp_path / "elsewhere" / "labels.json"
    os.makedirs(str(p.parent))
    p.write_bytes(b"x\n")
    assert P.main(["--release", "t1", "--file", str(p)]) == 0
    body = fake.posts()[0][2]["body"]
    assert "`labels.json`" in body and "elsewhere" not in body and sha(b"x\n") in body


@pytest.mark.parametrize("kw", [{"releases": ["audit-v2-labels"]}, {"tags": ["audit-v2-labels"]}])
def test_release_refuses_existing_tag(gh, tmp_path, kw):
    fake = gh(**kw)
    with pytest.raises(SystemExit) as e:
        P.main(["--release", "audit-v2-labels", "--file", str(labels(tmp_path))])
    assert e.value.code not in (0, None) and "already exists" in str(e.value.code)
    assert fake.posts() == []


def test_release_refuses_missing_repository_and_wrong_account(gh, tmp_path):
    p = labels(tmp_path)
    fake = gh(repo=False)
    with pytest.raises(SystemExit) as e:
        P.main(["--release", "t1", "--file", str(p)])
    assert "not found" in str(e.value.code) and fake.posts() == []
    fake = gh(login="someone-else")
    with pytest.raises(SystemExit) as e:
        P.main(["--release", "t1", "--file", str(p)])
    assert e.value.code not in (0, None) and fake.posts() == []


def test_release_argument_errors_make_no_call(gh, tmp_path):
    fake = gh()
    p = labels(tmp_path)
    for argv in (["--release", "t1"],                               # no --file
                 ["--release", "t1", "--file", str(tmp_path / "absent.json")],
                 ["--release", "bad tag", "--file", str(p)],
                 ["--release", "a/../b", "--file", str(p)],
                 ["--dry-run", "--file", str(p)],
                 ["--release", "t1", "--file", str(p), "--publish"]):
        with pytest.raises(SystemExit) as e:
            P.main(argv)
        assert e.value.code not in (0, None), argv
    assert fake.calls == []
