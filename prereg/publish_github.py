#!/usr/bin/env python3
"""Publish the frozen preregistration to a new public GitHub repository and record a server-side
timestamp (a GitHub release). Standard library + git only; run from routeprog/ on the Mac:

    /usr/bin/python3 -I prereg/publish_github.py --dry-run     # stage and list, no network
    /usr/bin/python3 -I prereg/publish_github.py --publish     # create repo, push, make release
    /usr/bin/python3 -I prereg/publish_github.py --release TAG --file PATH [--note TEXT]
                                                               # later commitment, existing repo

--release posts one more server-side timestamp to the EXISTING repository: a GitHub release TAG on
the current head of the default branch whose description carries sha256(PATH). The file itself is
not uploaded and nothing is pushed. It refuses if the repository is missing or TAG already exists
(as a release or as a bare tag), and prints the release's server `created_at`.

What is posted: every file of prereg/FREEZE_SHA256SUMS except WITHHELD (their hashes are in the
listing and the files are posted later), plus prereg/FREEZE_SHA256SUMS itself and a README.
Credential: the github.com entry of the macOS keychain (git credential-osxkeychain); the token is
never printed or written. Proxy variables are removed for every network call.
The timestamp that counts is the release's server-assigned `created_at` (and the push event),
not the commit date (PREREG section 13; prereg/FREEZE_RECORD.md).
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import re
import tempfile
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OWNER = "lixuan27"
REPO = "route-progress-prereg"
SUMS = "prereg/FREEZE_SHA256SUMS"
TAG = "prereg-v1.0"
WITHHELD = {
    "s0/audit_v2/audit_v2_key.json": "certificate output for the blind audit items; posted after the labels are scored (PREREG 4.2)",
}
PROXY_VARS = ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "all_proxy")


def env_noproxy():
    e = dict(os.environ)
    for k in PROXY_VARS:
        e.pop(k, None)
    return e


def token():
    out = subprocess.run(["git", "credential-osxkeychain", "get"], input="protocol=https\nhost=github.com\n\n",
                         capture_output=True, text=True, check=True, env=env_noproxy()).stdout
    for line in out.splitlines():
        if line.startswith("password="):
            return line[len("password="):]
    sys.exit("no github.com credential in the keychain")


def api(method, path, tok, body=None):
    req = urllib.request.Request("https://api.github.com" + path, method=method,
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + tok, "Accept": "application/vnd.github+json",
                                          "User-Agent": "prereg-publisher", "X-GitHub-Api-Version": "2022-11-28"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=60) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def publish_set():
    lines = open(os.path.join(ROOT, SUMS), encoding="utf-8").read().splitlines()
    files = [l.split("  ", 1)[1] for l in lines if l.strip()]
    missing = [w for w in WITHHELD if w not in files]
    if missing:  # a withheld name that matches nothing would silently publish the real file
        sys.exit("WITHHELD names not in FREEZE_SHA256SUMS: %s" % missing)
    posted = [f for f in files if f not in WITHHELD]
    assert not any("key" in os.path.basename(f) and f.startswith("s0/audit") for f in posted), posted
    return files, posted


def readme(sums_sha, files, posted):
    withheld = [f for f in files if f not in posted]
    w = "\n".join("- `%s`: %s" % (f, WITHHELD[f]) for f in withheld) or "- none"
    return f"""# Route Progress Below the Floor: preregistration v1.0

Preregistration of a study that asks whether a programmatic route-progress readout of near-zero
pretraining checkpoints (Delphi ladder, GSM8K) forecasts what a fixed outcome-reward RL recipe
extracts from them, and whether floor tiers alone forecast larger tiers before and after RL.

- The preregistration: `prereg/PREREG_v1.0.filled.md`.
- `prereg/FREEZE_SHA256SUMS` lists the sha256 of every frozen file ({len(files)} files).
  sha256 of that listing: `{sums_sha}`.
- The freeze time is the server timestamp of the GitHub release `{TAG}` of this repository,
  whose description carries the same sha256.

## Verify

```
shasum -a 256 prereg/FREEZE_SHA256SUMS            # must equal the value above and in the release
shasum -a 256 -c --ignore-missing prereg/FREEZE_SHA256SUMS
```

## Files listed in FREEZE_SHA256SUMS but posted later

{w}

GSM-Symbolic (CC BY-NC-ND 4.0) derived files are not included; only their hashes
(`s0/symbolic/SHA256SUMS`) and the script that regenerates them (`src/rp_symbolic.py`) are.
The RL recipe files are committed through their hash listing `s0/rl_recipe/SHA256SUMS`.
"""


def stage(dst):
    files, posted = publish_set()
    for f in posted + [SUMS]:
        src = os.path.join(ROOT, f)
        assert os.path.isfile(src), f
        os.makedirs(os.path.dirname(os.path.join(dst, f)), exist_ok=True)
        shutil.copy2(src, os.path.join(dst, f))
    sums_sha = sha256(os.path.join(ROOT, SUMS))
    open(os.path.join(dst, "README.md"), "w", encoding="utf-8").write(readme(sums_sha, files, posted))
    # every staged copy must equal its listed hash
    listed = dict(reversed(l.split("  ", 1)) for l in open(os.path.join(ROOT, SUMS), encoding="utf-8").read().splitlines() if l.strip())
    for f in posted:
        assert sha256(os.path.join(dst, f)) == listed[f], f
    return files, posted, sums_sha


def run(cmd, cwd, **kw):
    subprocess.run(cmd, cwd=cwd, check=True, env=env_noproxy(), **kw)


_TAG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")


def release(tag, path, note=None):
    """Create release `tag` on the default-branch head of the existing repository; the body
    carries sha256(path). Uploads no file. Returns the exit code."""
    if not _TAG.match(tag) or ".." in tag or tag.endswith((".", ".lock")):
        sys.exit("bad tag name %r (letters, digits, '.', '_', '-')" % tag)
    if not os.path.isfile(path):
        sys.exit("--file %s is not a regular file" % path)
    digest, size = sha256(path), os.path.getsize(path)
    real, real_root = os.path.realpath(path), os.path.realpath(ROOT)
    inside = os.path.commonpath([real, real_root]) == real_root
    shown = os.path.relpath(real, real_root).replace(os.sep, "/") if inside else os.path.basename(path)
    base = "/repos/%s/%s" % (OWNER, REPO)
    tok = token()
    st, me = api("GET", "/user", tok)
    if st != 200 or me.get("login") != OWNER:
        sys.exit("credential is not for %s (HTTP %s)" % (OWNER, st))
    st, repo = api("GET", base, tok)
    if st != 200:
        sys.exit("repository %s/%s not found (HTTP %s); --release needs the existing repository"
                 % (OWNER, REPO, st))
    branch = repo["default_branch"]
    st, _ = api("GET", base + "/releases/tags/" + tag, tok)
    if st != 404:
        sys.exit("release %s already exists or cannot be ruled out (HTTP %s); refusing" % (tag, st))
    st, _ = api("GET", base + "/git/ref/tags/" + tag, tok)
    if st != 404:
        sys.exit("tag %s already exists or cannot be ruled out (HTTP %s); refusing" % (tag, st))
    st, br = api("GET", base + "/branches/" + branch, tok)
    if st != 200:
        sys.exit("cannot read branch %s (HTTP %s)" % (branch, st))
    head = br["commit"]["sha"]
    body = ("sha256 of `%s` (%d bytes; the file is not posted here): %s\n\n"
            "Head of %s when this release was created: %s." % (shown, size, digest, branch, head))
    if note:
        body += "\n\n" + note
    st, rel = api("POST", base + "/releases", tok,
                  {"tag_name": tag, "target_commitish": head, "name": tag, "body": body})
    if st != 201:
        sys.exit("release not created (HTTP %s: %s)" % (st, rel.get("message")))
    out = {"repo": "https://github.com/%s/%s" % (OWNER, REPO), "tag": tag, "commit": head,
           "file": shown, "file_sha256": digest, "release_url": rel.get("html_url"),
           "release_created_at": rel["created_at"], "release_published_at": rel.get("published_at")}
    print(json.dumps(out, indent=1))
    print("release created_at", rel["created_at"])
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--publish", action="store_true")
    g.add_argument("--release", metavar="TAG", default=None,
                   help="existing repository: create release TAG carrying sha256 of --file")
    ap.add_argument("--file", default=None, help="with --release: the file whose sha256 is posted")
    ap.add_argument("--note", default=None, help="with --release: extra text for the description")
    ap.add_argument("--stage-dir", default=None)
    a = ap.parse_args(argv)
    if a.release is not None:
        if not a.file:
            ap.error("--release requires --file")
        return release(a.release, a.file, a.note)
    if a.file or a.note:
        ap.error("--file and --note are only valid with --release")
    dst = a.stage_dir or tempfile.mkdtemp(prefix="prereg_stage_")
    files, posted, sums_sha = stage(dst)
    print("staged %d of %d listed files (+FREEZE_SHA256SUMS, README) in %s" % (len(posted), len(files), dst))
    print("FREEZE_SHA256SUMS sha256", sums_sha)
    if a.dry_run:
        return 0
    tok = token()
    st, me = api("GET", "/user", tok)
    assert st == 200 and me.get("login") == OWNER, (st, me.get("login"))
    noreply = "%d+%s@users.noreply.github.com" % (me["id"], OWNER)
    st, _ = api("GET", "/repos/%s/%s" % (OWNER, REPO), tok)
    if st == 404:
        st, r = api("POST", "/user/repos", tok, {"name": REPO, "private": False, "auto_init": False,
                                                  "description": "Preregistration: route progress below the floor (frozen hashes and analysis code)"})
        assert st == 201, (st, r.get("message"))
        print("created", r["html_url"])
    else:
        sys.exit("repository %s/%s already exists; refusing to overwrite" % (OWNER, REPO))
    run(["git", "init", "-q", "-b", "main"], dst)
    run(["git", "add", "-A"], dst)
    msg = ("Freeze preregistration v1.0\n\nFREEZE_SHA256SUMS sha256 %s\n\n"
           "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n" % sums_sha)
    run(["git", "-c", "user.name=" + OWNER, "-c", "user.email=" + noreply, "commit", "-q", "-m", msg], dst)
    run(["git", "remote", "add", "origin", "https://github.com/%s/%s.git" % (OWNER, REPO)], dst)
    run(["git", "-c", "credential.helper=osxkeychain", "push", "-q", "origin", "main"], dst)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=dst, capture_output=True, text=True, check=True).stdout.strip()
    st, rel = api("POST", "/repos/%s/%s/releases" % (OWNER, REPO), tok,
                  {"tag_name": TAG, "target_commitish": head, "name": "Preregistration v1.0 (frozen)",
                   "body": "sha256 of prereg/FREEZE_SHA256SUMS: %s\n\nCommit %s." % (sums_sha, head)})
    assert st == 201, (st, rel.get("message"))
    out = {"repo": "https://github.com/%s/%s" % (OWNER, REPO), "commit": head, "release_url": rel["html_url"],
           "release_created_at": rel["created_at"], "release_published_at": rel.get("published_at"),
           "freeze_sums_sha256": sums_sha, "files_listed": len(files), "files_posted": len(posted)}
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(ROOT, "prereg", "publish_result.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
