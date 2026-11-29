#!/usr/bin/env python3
"""Publish preregistration v1.1 to the EXISTING public repository of v1.0 and record a server-side timestamp
(a GitHub release). Standard library + git only; run from routeprog/ on the Mac, after the v1.1 freeze:

    /usr/bin/python3 -I prereg/publish_v11.py --stage DIR      # build the exact upload set in DIR; contacts nothing
    /usr/bin/python3 -I prereg/publish_v11.py --dry-run        # the same into a temporary directory; contacts nothing
    /usr/bin/python3 -I prereg/publish_v11.py --publish        # new commit on the existing repo, then the release

Modelled on prereg/publish_github.py (frozen with v1.0, unchanged, and not used for v1.1: its --publish creates
a repository and refuses an existing one, and its --release posts the sha256 of a file on the existing repository,
not the file. v1.1 posts files, so it needs this script; PREREG v1.1 section 0.4 states the departure).

What is posted: every file of prereg/FREEZE_SHA256SUMS_v1.1 except WITHHELD, plus the listing itself and
README_v1.1.md. Nothing of v1.0 is touched: the commit ADDS files to the repository's default branch; a staged path
that already exists there with another content is a refusal, and the repository must still hold v1.0's
prereg/FREEZE_SHA256SUMS at its posted sha256 (V10_SUMS_SHA256).

WITHHELD (every name must be in the listing, or the run refuses: a name that matches nothing would publish the
real file). The audit key of v1.0 (s0/audit_v2/audit_v2_key.json) is not in v1.1's listing at all, so it cannot be
posted from here; it stays withheld as in v1.0, and a listing that names it is refused (NEVER_POST). Withheld of
v1.1, for the two reasons v1.0 section 13 already gives:
  * licence (CC BY-NC-ND 4.0): the G_null assignment of the template instances holds milestone values of
    GSM-Symbolic instances. Its sha256 is in the listing and in s0/gnull/SHA256SUMS; src/rp_gnull.py regenerates it;
  * cluster paths: v1.0 never posts a file that contains one verbatim ("a copy whose differences are only path
    and job-id substitutions may be posted with the results"). Eleven files of v1.1 hold such a path. The scan below
    refuses ANY staged file with a cluster or home path, so a file that gains one must be added to WITHHELD;
  * cluster identifiers (review_Q PB-1): the same rule taken to what a cluster path would show anyway -- the
    cluster login name, the remote-shell host alias, the scheduler account and QoS names, other projects'
    job names. Three files of v1.1 hold them (the submitter and two of its test files); v1.0 posted none.
    The scan refuses any staged file with one (IDENTIFIER).

Checks before anything is contacted (`stage`; each refuses with exit 3 and names file and line, never the match):
  1. the listing exists (v1.1 is frozen), every staged copy has its listed sha256, the listing is complete;
  2. every WITHHELD name is in the listing; no NEVER_POST name and no label / key / credential file name is staged;
  3. secrets scan of every staged text file (token formats, private keys, quoted credential assignments);
  4. e-mail scan: no address at all, except the no-reply addresses of ALLOWED_EMAILS;
  5. path scan: no cluster or home path (PRIVATE_PATH) in any staged file;
  6. identifier scan: no cluster login name, host alias, scheduler account or QoS name (IDENTIFIER);
  7. the values of the filled document are real: prereg/v11_opsmoke_values.json says "dry_run": false, and
     `fill_prereg_v11.py --check` passes on the tree (a tree frozen from dummy values is never staged).
Credential: the github.com entry of the macOS keychain (git credential-osxkeychain), as in publish_github.py; the
token is never printed or written. Proxy variables are removed for every network call.
The timestamp that counts is the release's server-assigned `created_at` (prereg/FREEZE_RECORD.md).
If the release call fails AFTER the push (exit 4, "was pushed but the release was not created"), run --publish again:
it finds the pushed commit at the head of the default branch (its message carries the sha256 of the listing, it adds
exactly the upload set, every file has its staged content), makes no second commit, creates the release on that
commit and writes prereg/publish_result_v1.1.json. That file is never written by hand (final review F2).
Exit codes: 0 done; 2 bad call; 3 a pre-publish check refused; 4 the repository is not in the expected state.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OWNER = "lixuan27"
REPO = "route-progress-prereg"
SUMS = "prereg/FREEZE_SHA256SUMS_v1.1"
TAG = "prereg-v1.1"
README = "README_v1.1.md"
V10_SUMS = "prereg/FREEZE_SHA256SUMS"
V10_SUMS_SHA256 = "dc5c2bfda392cf4c218a55d6100f404de8146aeaac1cf5d5ce515a571d7183b4"      # release prereg-v1.0
RESULT = "prereg/publish_result_v1.1.json"
_LICENCE = ("GSM-Symbolic (CC BY-NC-ND 4.0) derived: the G_null assignment of the template instances holds milestone values "
            "of GSM-Symbolic instances. Hash posted here and in s0/gnull/SHA256SUMS; regenerated by src/rp_gnull.py from the "
            "files src/rp_symbolic.py regenerates (same rule as v1.0 for the GSM-Symbolic derived files)")
_PATHS = ("contains cluster paths and is never posted verbatim (PREREG v1.0 section 13, as for the recipe files); a copy "
          "whose differences are only path substitutions may be posted with the results")
_IDENT = ("contains cluster identifiers (login name, host alias, scheduler account and QoS names, other projects' job "
          "names) and is not posted verbatim, by the rule of PREREG v1.0 section 13 for cluster paths; a copy whose "
          "differences are only substitutions of these names may be posted with the results")
WITHHELD = {
    "cluster/rp_g0_submit.py": _IDENT,
    "tests/test_o_package.py": _IDENT,
    "tests/test_p_package.py": _IDENT,
    "s0/gnull/gnull_symbolic.json": _LICENCE,
    "rl/rp_runlib.py": _PATHS,
    "rl/launch_rl.sh": _PATHS,
    "cluster/rp_readout_job.sh": _PATHS,
    "cluster/rp_deploy.sh": _PATHS,
    "cluster/rp_rl_e4_textcheck.py": _PATHS,
    "cluster/sbatch/rp_g0_readout.sbatch": _PATHS,
    "cluster/sbatch/rp_g0_rl.sbatch": _PATHS,
    "cluster/sbatch/rp_eval_cpu.sbatch": _PATHS,
    "ops/g0/g0_plan.json": _PATHS,
    "s0/assets/bf16_conversions.json": _PATHS,
    "tests/test_readout_pipeline.py": _PATHS,
}
NEVER_POST = ("s0/audit_v2/audit_v2_key.json",)        # withheld by v1.0 until the audit labels are scored (PREREG 4.2)
# file names that are never posted, whatever lists them: audit keys, label files, credential stores
BAD_NAME = re.compile(r"(^|/)(audit[^/]*key[^/]*|[^/]*_key\.json|labels?(_[^/]*)?\.(json|jsonl|csv)|[^/]*\.env|\.netrc|"
                      r"id_[a-z0-9]+(\.pub)?|[^/]*\.pem|credentials(\.json)?|tokens?\.(env|json|txt))$", re.I)
ALLOWED_EMAILS = ("noreply@anthropic.com",)            # plus <id>+<user>@users.noreply.github.com
SECRET_PATTERNS = (
    ("github token", re.compile(r"\b(gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})")),
    ("huggingface token", re.compile(r"\bhf_[A-Za-z0-9]{30,}")),
    ("api key (sk-)", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}")),
    ("aws access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("slack token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}")),
    ("private key block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("credential assignment", re.compile(
        r"(?i)\b[A-Z0-9_]*(API_?KEY|SECRET|PASSWORD|PASSWD|TOKEN)\b\s*[=:]\s*[\"'][A-Za-z0-9+/_\-]{16,}[\"']")),
    ("bearer literal", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9_\-.]{20,}")),
)
# a cluster or home path in a posted file (the pattern is written so that this file does not match itself)
PRIVATE_PATH = re.compile(r"/public/+home/|/Users/+[A-Za-z0-9._-]+/|(?<![A-Za-z0-9._-])/home/+[A-Za-z0-9._-]+/")
# cluster identifiers in a posted file (review_Q PB-1). Written in pieces so that this file does not match itself:
# the cluster login name (the public account name OWNER, which ends in digits, is not one), the host alias, the
# scheduler account and its QoS names. (Bare node names are not scanned: one stands in a comment of the reading
# sampler src/rp_readout.py, whose hash the smoke tests ran under; it names no person, account or address.)
_LOGIN, _ACCOUNT = "lix" + "uan", "ma" + "yi"
IDENTIFIER = (
    ("cluster login name or host alias", re.compile(r"(?<![A-Za-z0-9])%s(?!27)" % _LOGIN)),
    ("scheduler account or QoS name", re.compile(r"(?<![A-Za-z0-9])%s(?![A-Za-z0-9])|(?<![A-Za-z0-9])%s_[a-z]" % (_ACCOUNT, _ACCOUNT))),
)
VALUES = "prereg/v11_opsmoke_values.json"
FILL = "prereg/fill_prereg_v11.py"
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
PROXY_VARS = ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "all_proxy")


class Refused(Exception):
    """A pre-publish check failed (exit 3) or the repository is not as expected (exit 4)."""

    def __init__(self, msg, code=3):
        Exception.__init__(self, msg)
        self.code = code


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
    raise Refused("no github.com credential in the keychain", 4)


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


def read_listing(root):
    """[(sha256, path)] of the v1.1 listing. Refuses when v1.1 is not frozen or a line is not `<sha256>  <path>`."""
    p = os.path.join(root, SUMS)
    if not os.path.isfile(p):
        raise Refused(f"{SUMS} does not exist: PREREG v1.1 is not frozen; nothing can be published")
    out = []
    for i, line in enumerate(open(p, encoding="utf-8").read().splitlines(), 1):
        if not line.strip():
            continue
        m = re.match(r"^([0-9a-f]{64})  (\S.*)$", line)
        if not m or m.group(2).startswith(("/", "../")) or "/../" in m.group(2):
            raise Refused(f"{SUMS} line {i} is not `<sha256>  <relative path>`")
        out.append((m.group(1), m.group(2)))
    if len({f for _, f in out}) != len(out) or not out:
        raise Refused(f"{SUMS} is empty or lists a path twice")
    return out


def publish_set(root):
    """(files listed, files posted). Every WITHHELD name must match a listed file."""
    files = [f for _, f in read_listing(root)]
    missing = [w for w in WITHHELD if w not in files]
    if missing:       # a withheld name that matches nothing would silently publish the real file
        raise Refused(f"WITHHELD names not in {SUMS}: {missing}")
    never = [f for f in files if f in NEVER_POST]
    if never:
        raise Refused(f"{SUMS} lists {never}: a file v1.0 withholds is not posted by this script")
    posted = [f for f in files if f not in WITHHELD]
    bad = [f for f in posted if BAD_NAME.search(f)]
    if bad:
        raise Refused(f"label / key / credential file name in the upload set: {bad}")
    if README in files or SUMS in files:
        raise Refused(f"{SUMS} must not list {README} or itself")
    return files, posted


def allowed_email(addr):
    a = addr.lower()
    return a in ALLOWED_EMAILS or a.endswith("@users.noreply.github.com")


def scan_text(rel, text):
    """Hits of the secrets and e-mail scans in one file: [(file, line number, kind)]. The matched text is never
    returned (a hit is a secret until shown otherwise)."""
    hits = []
    for n, line in enumerate(text.splitlines(), 1):
        for kind, pat in SECRET_PATTERNS:
            if pat.search(line):
                hits.append((rel, n, kind))
        for m in EMAIL.finditer(line):
            if not allowed_email(m.group(0)):
                hits.append((rel, n, "e-mail address"))
        if PRIVATE_PATH.search(line):
            hits.append((rel, n, "cluster or home path (withhold the file: PREREG v1.0 section 13)"))
        for kind, pat in IDENTIFIER:
            if pat.search(line):
                hits.append((rel, n, kind + " (withhold the file, or take the name out of it before the freeze)"))
    return hits


def scan_staged(dst, rels):
    """Scan every staged file. A file that is not UTF-8 text is refused as well (nothing binary is in the set)."""
    hits = []
    for rel in rels:
        with open(os.path.join(dst, rel), "rb") as f:
            raw = f.read()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            hits.append((rel, 0, "not UTF-8 text: cannot be scanned"))
            continue
        hits += scan_text(rel, text)
    return hits


def readme(sums_sha, files, posted):
    withheld = [f for f in files if f not in posted]
    w = "\n".join("- `%s`: %s" % (f, WITHHELD[f]) for f in withheld) or "- none"
    return f"""# Route Progress Below the Floor: preregistration v1.1

Version 1.1 of the preregistration in this repository. It adds to v1.0 (release `prereg-v1.0`, unchanged: the
files and the listing `prereg/FREEZE_SHA256SUMS` of v1.0 are as posted) the code and the checkpoint hashes that
v1.0 said would enter before the first job on a registered checkpoint, and the departures decided since.

- The preregistration v1.1: `prereg/PREREG_v1.1.filled.md`. It lists every change against v1.0.
- `{SUMS}` lists the sha256 of every file frozen with v1.1 ({len(files)} files).
  sha256 of that listing: `{sums_sha}`.
- The freeze time of v1.1 is the server timestamp of the GitHub release `{TAG}` of this repository, whose
  description carries the same sha256.

## Verify

```
shasum -a 256 {SUMS}            # must equal the value above and in the release
shasum -a 256 -c --ignore-missing {SUMS}
```

## Files listed in {SUMS.split('/')[-1]} but not posted

{w}

Still withheld from v1.0: `s0/audit_v2/audit_v2_key.json` (posted after the audit labels are scored).
"""


def fill_check(root):
    """`fill_prereg_v11.py --check` on the tree: (exit code, the first lines of what it printed). 0 = the filled
    document is the template filled with the values file, which is not marked as dummy values. The output is kept
    (final review F3): the check also fails when ops/v11/OP_SMOKE_RUNBOOK.md, which is not frozen, changed after the
    fill, and the refusal must say so instead of blaming the filled document."""
    r = subprocess.run(["/usr/bin/python3", "-I", os.path.join(root, FILL), "--root", root, "--check"],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    lines = [x.strip() for x in (r.stdout or "").splitlines() if x.strip()]
    return r.returncode, " / ".join(lines[:4])[:600]


def values_problem(root, files):
    """review_Q PB-3: why the frozen tree must not be posted for its VALUES, or None. The frozen freeze.py cannot
    tell dummy values from real ones; the values file can ("dry_run"), and the fill script can show that the filled
    document is the template filled with exactly that file."""
    if VALUES not in files:
        return f"{SUMS} does not list {VALUES}"
    try:
        with open(os.path.join(root, VALUES), encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, ValueError) as e:
        return f"{VALUES} cannot be read ({e.__class__.__name__})"
    if not isinstance(doc, dict) or doc.get("dry_run") is not False:
        return (f"{VALUES} does not say \"dry_run\": false: this tree was filled from dummy values (a rehearsal); it is "
                "never staged or posted")
    res = fill_check(root)
    rc, said = res if isinstance(res, tuple) else (res, "")
    if rc != 0:
        return (f"`{FILL} --check` rc={rc}: the filled document is not the current fill of the template with {VALUES}, "
                "or an input of the fill changed after it (the runbook must stay byte-identical until the publish result "
                f"is written). The check said: {said or '(nothing)'}")
    return None


def stage(root, dst):
    """Build the exact upload set of v1.1 in `dst` (which must be empty or absent) and run every pre-publish
    check. Contacts nothing. Returns {"files", "posted", "sums_sha256", "staged"}. A refusal leaves `dst` empty:
    a refused set must never be mistaken for an approved one."""
    if os.path.exists(dst) and os.listdir(dst):
        raise Refused(f"stage directory {dst} is not empty", 2)
    listing = read_listing(root)
    files, posted = publish_set(root)
    bad = values_problem(root, files)
    if bad:
        raise Refused(bad)
    try:
        return _stage(root, dst, listing, files, posted)
    except Refused:
        for name in (os.listdir(dst) if os.path.isdir(dst) else []):
            p = os.path.join(dst, name)
            shutil.rmtree(p) if os.path.isdir(p) and not os.path.islink(p) else os.remove(p)
        raise


def _stage(root, dst, listing, files, posted):
    listed = {f: h for h, f in listing}
    for f in posted + [SUMS]:
        src = os.path.join(root, f)
        if not os.path.isfile(src) or os.path.islink(src):
            raise Refused(f"{f} is listed but is not a regular file")
        os.makedirs(os.path.dirname(os.path.join(dst, f)) or dst, exist_ok=True)
        shutil.copy2(src, os.path.join(dst, f))
    sums_sha = sha256(os.path.join(root, SUMS))
    with open(os.path.join(dst, README), "w", encoding="utf-8") as fh:
        fh.write(readme(sums_sha, files, posted))
    wrong = [f for f in posted if sha256(os.path.join(dst, f)) != listed[f]]
    if wrong:         # a file changed after the freeze: the listing no longer describes the tree
        raise Refused(f"staged copies differ from their listed sha256 (changed after the freeze): {wrong}")
    staged = sorted(posted + [SUMS, README])
    on_disk = sorted(os.path.relpath(os.path.join(d, f), dst).replace(os.sep, "/")
                     for d, _, fs in os.walk(dst) for f in fs)
    if on_disk != staged:
        raise Refused(f"the stage directory holds other files than the upload set: {sorted(set(on_disk) ^ set(staged))}")
    for w in list(WITHHELD) + list(NEVER_POST):
        if os.path.exists(os.path.join(dst, w)):
            raise Refused(f"a withheld file is in the stage directory: {w}")
    hits = scan_staged(dst, staged)
    if hits:
        shown = "; ".join(f"{f}:{n} ({k})" for f, n, k in hits[:20])
        raise Refused(f"pre-publish scan: {len(hits)} hit(s), nothing is published: {shown}")
    return {"files": files, "posted": posted, "sums_sha256": sums_sha, "staged": staged}


def git(args, cwd, capture=False):
    r = subprocess.run(["git"] + list(args), cwd=cwd, check=True, env=env_noproxy(),
                       capture_output=capture, text=True)
    return r.stdout if capture else None


def pushed_commit_is_this_freeze(clone, staged, msg):
    """True iff the head commit of the clone is the commit an earlier run of this script made for THIS listing:
    its message is exactly the message of this freeze (it carries the sha256 of the v1.1 listing and of v1.0's), it
    has one parent, and against that parent it only adds files, all of them of the staged upload set (a staged file
    that v1.0 already held with the same content is not added again). The caller has already shown that every staged
    file is in the clone with its staged content. Anything else that leaves nothing to commit stays a refusal."""
    if git(["log", "-1", "--format=%B", "HEAD"], clone, capture=True).strip() != msg.strip():
        return False
    if len(git(["rev-list", "--parents", "-1", "HEAD"], clone, capture=True).split()) != 2:
        return False
    diff = [l.split("\t") for l in git(["diff-tree", "-r", "--no-commit-id", "--name-status", "--no-renames",
                                         "HEAD~1", "HEAD"], clone, capture=True).splitlines() if l.strip()]
    return bool(diff) and all(len(d) == 2 and d[0] == "A" and d[1] in staged for d in diff)


def publish(root, dst, tok_fn=token, api_fn=api, remote_url=None, work=None, write_result=True):
    """Stage, then: the repository must exist with v1.0 as posted and without a release / tag TAG; clone it, add
    the staged files as ONE new commit on the default branch, push, create the release. A second run after a
    release call that failed finds that commit already pushed and only creates the release (see the module text). `tok_fn`, `api_fn`,
    `remote_url`, `work`: injected by the tests (a fake API and a local bare repository)."""
    st_ = stage(root, dst)
    sums_sha = st_["sums_sha256"]
    tok = tok_fn()
    base = f"/repos/{OWNER}/{REPO}"
    st, me = api_fn("GET", "/user", tok)
    if st != 200 or me.get("login") != OWNER:
        raise Refused(f"the credential is not for {OWNER} (HTTP {st})", 4)
    st, repo = api_fn("GET", base, tok)
    if st != 200:
        raise Refused(f"repository {OWNER}/{REPO} not found (HTTP {st}); v1.1 goes to the EXISTING repository", 4)
    branch = repo["default_branch"]
    for what, path in (("release", f"{base}/releases/tags/{TAG}"), ("tag", f"{base}/git/ref/tags/{TAG}")):
        st, _ = api_fn("GET", path, tok)
        if st != 404:
            raise Refused(f"{what} {TAG} already exists or cannot be ruled out (HTTP {st}); refusing", 4)
    url = remote_url or f"https://github.com/{OWNER}/{REPO}.git"
    work = work or tempfile.mkdtemp(prefix="prereg_v11_clone_")
    os.makedirs(work, exist_ok=True)
    clone = os.path.join(work, "repo")
    if os.path.exists(clone):
        raise Refused(f"{clone} exists already: a clone directory is never reused", 2)
    git(["-c", "credential.helper=osxkeychain", "clone", "-q", "--branch", branch, "--single-branch", url, clone], work)
    v10 = os.path.join(clone, V10_SUMS)
    if not os.path.isfile(v10) or sha256(v10) != V10_SUMS_SHA256:
        raise Refused(f"the repository's {V10_SUMS} is not the listing posted with v1.0 ({V10_SUMS_SHA256[:16]}...)", 4)
    before = git(["rev-parse", "HEAD"], clone, capture=True).strip()
    clash = []
    for f in st_["staged"]:
        tgt = os.path.join(clone, f)
        if os.path.exists(tgt):
            if sha256(tgt) != sha256(os.path.join(dst, f)):
                clash.append(f)
            continue
        os.makedirs(os.path.dirname(tgt) or clone, exist_ok=True)
        shutil.copy2(os.path.join(dst, f), tgt)
    if clash:
        raise Refused(f"paths of v1.1 exist in the repository with another content (v1.0 is never overwritten): {clash}", 4)
    git(["add", "-A"], clone)
    changed = git(["status", "--porcelain"], clone, capture=True).splitlines()
    msg = ("Freeze preregistration v1.1\n\n%s sha256 %s\n\nAdds the v1.1 file set; nothing of v1.0 is changed "
           "(%s sha256 %s).\n\nCo-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>\n"
           % (SUMS.split("/")[-1], sums_sha, V10_SUMS, V10_SUMS_SHA256))
    if not changed and pushed_commit_is_this_freeze(clone, st_["staged"], msg):
        # An earlier run pushed this very commit and its release call failed (the release and the tag were just
        # seen absent). No second commit, no push: the release is created on the commit that is there.
        head = before
        before = git(["rev-parse", "HEAD~1"], clone, capture=True).strip()
    else:
        if not changed or any(not l.startswith("A ") for l in changed):
            raise Refused(f"the commit would not be a pure addition of files ({len(changed)} change(s))", 4)
        noreply = "%d+%s@users.noreply.github.com" % (me["id"], OWNER)
        git(["-c", "user.name=" + OWNER, "-c", "user.email=" + noreply, "commit", "-q", "-m", msg], clone)
        head = git(["rev-parse", "HEAD"], clone, capture=True).strip()
        if git(["rev-parse", "HEAD~1"], clone, capture=True).strip() != before:
            raise Refused("the new commit is not a direct child of the repository's head", 4)
        git(["-c", "credential.helper=osxkeychain", "push", "-q", "origin", f"HEAD:{branch}"], clone)   # fast-forward only
    st, rel = api_fn("POST", base + "/releases", tok,
                     {"tag_name": TAG, "target_commitish": head, "name": "Preregistration v1.1 (frozen)",
                      "body": "sha256 of %s: %s\n\nCommit %s (parent %s). Preregistration v1.0 is unchanged: sha256 of "
                              "%s %s, release prereg-v1.0." % (SUMS, sums_sha, head, before, V10_SUMS, V10_SUMS_SHA256)})
    if st != 201:
        raise Refused(f"the commit {head} was pushed but the release was not created (HTTP {st}: {rel.get('message')}); "
                      "run --publish again: it creates the release on that commit and writes the result file "
                      "(never write that file by hand)", 4)
    out = {"repo": f"https://github.com/{OWNER}/{REPO}", "tag": TAG, "commit": head, "parent": before,
           "release_url": rel.get("html_url"), "release_created_at": rel["created_at"],
           "release_published_at": rel.get("published_at"), "freeze_sums_v11_sha256": sums_sha,
           "files_listed": len(st_["files"]), "files_posted": len(st_["posted"]),
           "withheld": sorted(set(st_["files"]) - set(st_["posted"]))}
    if write_result:
        with open(os.path.join(root, RESULT), "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
    return out


def main(argv=None, **inject):
    ap = argparse.ArgumentParser(description="publish PREREG v1.1 to the existing repository (after the freeze)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--stage", metavar="DIR", default=None, help="build the exact upload set in DIR; contacts nothing")
    g.add_argument("--dry-run", action="store_true", help="--stage into a temporary directory; contacts nothing")
    g.add_argument("--publish", action="store_true")
    ap.add_argument("--root", default=ROOT, help="the routeprog tree (tests: a temporary copy)")
    a = ap.parse_args(argv)
    try:
        if not a.publish:
            dst = a.stage or tempfile.mkdtemp(prefix="prereg_v11_stage_")
            s = stage(a.root, dst)
            print("staged %d of %d listed files (+%s, %s) in %s; nothing was contacted"
                  % (len(s["posted"]), len(s["files"]), SUMS.split("/")[-1], README, dst))
            print("withheld:", sorted(set(s["files"]) - set(s["posted"])))
            print("pre-publish scans: 0 hits in %d files" % len(s["staged"]))
            print(SUMS.split("/")[-1], "sha256", s["sums_sha256"])
            return 0
        out = publish(a.root, tempfile.mkdtemp(prefix="prereg_v11_stage_"), **inject)
        print(json.dumps(out, indent=1))
        print("release created_at", out["release_created_at"])
        return 0
    except Refused as e:
        print(f"RP_PUBLISH_V11_REFUSED: {e}", file=sys.stderr)
        return e.code


if __name__ == "__main__":
    sys.exit(main())
