#!/usr/bin/env python3
"""Publish preregistration v1.2 to the EXISTING public repository of v1.0 and v1.1 and record a server-side
timestamp (a GitHub release). Standard library + git only; run from routeprog/ on the Mac, after the v1.2 freeze:

    /usr/bin/python3 -I prereg/publish_v12.py --stage DIR      # build the exact upload set in DIR; contacts nothing
    /usr/bin/python3 -I prereg/publish_v12.py --dry-run        # the same into a temporary directory; contacts nothing
    /usr/bin/python3 -I prereg/publish_v12.py --publish        # new commit on the existing repo, then the release

Modelled on prereg/publish_v11.py (frozen with v1.1, unchanged, and not used for v1.2: its commit may only ADD
files, and v1.2 changes files that v1.1 posted).

What is posted: every file of prereg/FREEZE_SHA256SUMS_v1.2 except WITHHELD, plus the listing itself and
README_v1.2.md. The commit ADDS files to the repository's default branch and UPDATES IN PLACE exactly the files
that v1.2 supersedes and v1.1 posted: a path that is in both listings, that v1.1 did not withhold, whose content in
the repository has the sha256 the v1.1 listing gives it, and whose v1.2 content differs. Their v1.1 contents stay
available at tag prereg-v1.1 (the tag must exist). Any other staged path that exists in the repository with another
content is a refusal. Nothing is ever deleted. The repository must still hold v1.0's prereg/FREEZE_SHA256SUMS
(V10_SUMS_SHA256) and v1.1's prereg/FREEZE_SHA256SUMS_v1.1 (V11_SUMS_SHA256) as posted; neither is ever a path of
the upload set.

WITHHELD (every name must be in the listing, or the run refuses: a name that matches nothing would publish the
real file). The set was decided by scanning the files of prereg/freeze_manifest_v1.2.txt with the patterns below;
the reasons are the ones of v1.1 (PREREG v1.0 section 13):
  * cluster paths: a file that contains one is never posted verbatim. The scan refuses ANY staged file with a
    cluster or home path, so a file that gains one must be added to WITHHELD;
  * cluster identifiers: the cluster login name, the remote-shell host alias, the scheduler account and QoS names.
    The scan refuses any staged file with one (IDENTIFIER).
A file that v1.1 POSTED and v1.2 supersedes cannot be withheld here: its v1.1 content would stay at the head of the
repository as if it were current. That is a refusal (exit 3): the file must be made postable or handled explicitly.
The audit key of v1.0 (s0/audit_v2/audit_v2_key.json) stays withheld (NEVER_POST); the files v1.1 withheld and v1.2
does not list stay withheld as v1.1's README says.

Checks before anything is contacted (`stage`; each refuses with exit 3 and names file and line, never the match):
  1. the listing exists (v1.2 is frozen), every staged copy has its listed sha256, the listing is complete;
  2. every WITHHELD name is in the listing; no NEVER_POST name and no label / key / credential file name is staged;
     the tree's v1.1 listing is the posted one; no file v1.1 posted and v1.2 supersedes is withheld;
  3. secrets scan of every staged text file (token formats, private keys, quoted credential assignments);
  4. e-mail scan: no address at all, except the no-reply addresses of ALLOWED_EMAILS;
  5. path scan: no cluster or home path (PRIVATE_PATH) in any staged file;
  6. identifier scan: no cluster login name, host alias, scheduler account or QoS name (IDENTIFIER);
  7. the document prereg/PREREG_v1.2.md is listed, posted and has no '{{' placeholder left (the literal '{{...}}'
     is allowed), and `freeze.py --check` with the v1.2 arguments passes on the tree (v1.2 has no template, no fill
     script and no values file: the document is written with its values).
Credential: the github.com entry of the macOS keychain (git credential-osxkeychain), as in publish_v11.py; the
token is never printed or written. Proxy variables are removed for every network call.
The timestamp that counts is the release's server-assigned `created_at` (prereg/FREEZE_RECORD.md).
If the release call fails AFTER the push (exit 4, "was pushed but the release was not created"), run --publish again:
it finds the pushed commit at the head of the default branch (its message carries the sha256 of the listing, it adds
or updates only paths of the upload set, every update is one this script may make, every file has its staged
content), makes no second commit, creates the release on that commit and writes prereg/publish_result_v1.2.json.
That file is never written by hand.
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
SUMS = "prereg/FREEZE_SHA256SUMS_v1.2"
TAG = "prereg-v1.2"
README = "README_v1.2.md"
RESULT = "prereg/publish_result_v1.2.json"
RESULT_KEY = "freeze_sums_v12_sha256"
MANIFEST = "prereg/freeze_manifest_v1.2.txt"
DOC = "prereg/PREREG_v1.2.md"
FREEZE = "prereg/freeze.py"
V11_SUMS = "prereg/FREEZE_SHA256SUMS_v1.1"
V11_SUMS_SHA256 = "aec275b53843ee0fcde8ae4b686a646d77335c7cc61ae79896fa915968a95754"      # release prereg-v1.1
V11_TAG = "prereg-v1.1"
V10_SUMS = "prereg/FREEZE_SHA256SUMS"
V10_SUMS_SHA256 = "dc5c2bfda392cf4c218a55d6100f404de8146aeaac1cf5d5ce515a571d7183b4"      # release prereg-v1.0
# the files of the v1.1 listing that v1.1 did NOT post (prereg/publish_v11.py WITHHELD, prereg/publish_result_v1.1.json
# "withheld"). Every other file of the v1.1 listing is in the repository with its v1.1 content.
V11_WITHHELD = frozenset((
    "cluster/rp_deploy.sh", "cluster/rp_g0_submit.py", "cluster/rp_readout_job.sh", "cluster/rp_rl_e4_textcheck.py",
    "cluster/sbatch/rp_eval_cpu.sbatch", "cluster/sbatch/rp_g0_readout.sbatch", "cluster/sbatch/rp_g0_rl.sbatch",
    "ops/g0/g0_plan.json", "rl/launch_rl.sh", "rl/rp_runlib.py", "s0/assets/bf16_conversions.json",
    "s0/gnull/gnull_symbolic.json", "tests/test_o_package.py", "tests/test_p_package.py", "tests/test_readout_pipeline.py",
))
_LICENCE = ("GSM-Symbolic (CC BY-NC-ND 4.0) derived: the G_null assignment of the template instances holds milestone values "
            "of GSM-Symbolic instances. Hash posted here and in s0/gnull/SHA256SUMS; regenerated by src/rp_gnull.py from the "
            "files src/rp_symbolic.py regenerates (same rule as v1.0 for the GSM-Symbolic derived files)")
_PATHS = ("contains cluster paths and is never posted verbatim (PREREG v1.0 section 13, as for the recipe files); a copy "
          "whose differences are only path substitutions may be posted with the results")
_IDENT = ("contains cluster identifiers (login name, host alias, scheduler account and QoS names, other projects' job "
          "names) and is not posted verbatim, by the rule of PREREG v1.0 section 13 for cluster paths; a copy whose "
          "differences are only substitutions of these names may be posted with the results")
# v1.2 lists no GSM-Symbolic derived file, so _LICENCE has no entry here (the file v1.1 withheld for it is not listed
# again and stays withheld). A file with a cluster path carries _PATHS, one with identifiers only carries _IDENT.
WITHHELD = {
    "cluster/rp_g0_submit.py": _IDENT,
    "tests/test_o_package.py": _IDENT,
    "tests/test_p_package.py": _IDENT,
    "rl/rp_runlib.py": _PATHS,
    "rl/launch_rl.sh": _PATHS,
    "cluster/rp_build_env.sh": _PATHS,
    "cluster/sbatch/rp_g0_readout.sbatch": _PATHS,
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
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
PROXY_VARS = ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "all_proxy")
DOC_TOKEN = "{{...}}"                                  # the literal mention of the placeholder syntax (freeze.py)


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


def parse_listing(text, name):
    """[(sha256, path)] of a listing in sha256sum format. Refuses a line that is not `<sha256>  <relative path>`."""
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        m = re.match(r"^([0-9a-f]{64})  (\S.*)$", line)
        if not m or m.group(2).startswith(("/", "../")) or "/../" in m.group(2):
            raise Refused(f"{name} line {i} is not `<sha256>  <relative path>`")
        out.append((m.group(1), m.group(2)))
    if len({f for _, f in out}) != len(out) or not out:
        raise Refused(f"{name} is empty or lists a path twice")
    return out


def read_listing(root):
    """[(sha256, path)] of the v1.2 listing. Refuses when v1.2 is not frozen."""
    p = os.path.join(root, SUMS)
    if not os.path.isfile(p):
        raise Refused(f"{SUMS} does not exist: PREREG v1.2 is not frozen; nothing can be published")
    return parse_listing(open(p, encoding="utf-8").read(), SUMS)


def v11_listing(root):
    """{path: sha256} of the v1.1 listing of the tree, which must be the posted one (V11_SUMS_SHA256): it says which
    content the repository holds for every file v1.1 posted."""
    p = os.path.join(root, V11_SUMS)
    if not os.path.isfile(p) or sha256(p) != V11_SUMS_SHA256:
        raise Refused(f"{V11_SUMS} of this tree is missing or is not the listing posted with v1.1 "
                      f"({V11_SUMS_SHA256[:16]}...): what v1.2 supersedes cannot be told")
    return {f: h for h, f in parse_listing(open(p, encoding="utf-8").read(), V11_SUMS)}


def publish_set(root):
    """(files listed, files posted, {path: v1.1 sha256} of the superseded files v1.1 posted). Every WITHHELD name
    must match a listed file; no file that v1.1 posted and v1.2 lists again may be withheld."""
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
    own = [f for f in files if f in (README, SUMS, V11_SUMS, V10_SUMS) or re.match(r"^README(_v[0-9.]+)?\.md$", f)]
    if own:
        raise Refused(f"{SUMS} must not list a listing or a README of the repository: {own}")
    v11 = v11_listing(root)
    superseded = {f: v11[f] for f in files if f in v11 and f not in V11_WITHHELD}
    stale = sorted(f for f in superseded if f in WITHHELD)
    if stale:         # the repository would keep showing the v1.1 content of a file v1.2 changed
        raise Refused(f"v1.1 posted {stale} and v1.2 lists them again, but they are WITHHELD here: their v1.1 content "
                      "would stay at the head of the repository as if current. Make them postable (take the cluster "
                      "path / identifier out before the freeze) or handle them explicitly; nothing is left stale silently")
    return files, posted, superseded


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


def readme(sums_sha, files, posted, superseded):
    withheld = [f for f in files if f not in posted]
    w = "\n".join("- `%s`: %s" % (f, WITHHELD[f]) for f in withheld) or "- none"
    p = "\n".join("- `%s`" % f for f in posted) or "- none"
    s = "\n".join("- `%s` (v1.1 sha256 `%s`)" % (f, superseded[f]) for f in sorted(superseded)) or "- none"
    return f"""# Route Progress Below the Floor: preregistration v1.2

Version 1.2 of the preregistration in this repository. It adds to v1.1 (release `{V11_TAG}`) and v1.0 (release
`prereg-v1.0`) the postable files that are new in v1.2, and updates the files of the v1.1 post that v1.2 changes
(the other changed files of the v1.1 listing stay withheld; their sha256 is in the listing). Every file of the v1.0
and v1.1 listings that `{SUMS}` does not name is unchanged; the listings `{V10_SUMS}` and `{V11_SUMS}` are as
posted.

- The preregistration v1.2: `{DOC}`. It lists every change against v1.1.
- `{SUMS}` lists the sha256 of every file frozen with v1.2 ({len(files)} files).
  sha256 of that listing: `{sums_sha}`.
- The freeze time of v1.2 is the server timestamp of the GitHub release `{TAG}` of this repository, whose
  description carries the same sha256.

## Files changed by v1.2 are updated in place

The commit of v1.2 adds the new files and updates in place, in this same commit, the files that v1.1 posted and
v1.2 changes. Their v1.1 contents stay available at tag `{V11_TAG}` (`git show {V11_TAG}:<path>`); at the head
of the repository such a file has the sha256 of `{SUMS}`, not the one of `{V11_SUMS}`.
Nothing is deleted. Files v1.1 posted that are listed again (a line whose sha256 equals the v1.1 line is unchanged):

{s}

## Verify

```
shasum -a 256 {SUMS}            # must equal the value above and in the release
shasum -a 256 -c --ignore-missing {SUMS}
```

(`--ignore-missing` skips the files that are listed but not posted. Checking `{V11_SUMS}` at the
head reports the files updated in place as changed; check it at tag `{V11_TAG}`.)

## Files of {SUMS.split('/')[-1]} posted here

{p}

## Files listed in {SUMS.split('/')[-1]} but not posted

{w}

Still withheld from v1.1: the files `README_v1.1.md` names, unless posted above. Still withheld from v1.0:
`s0/audit_v2/audit_v2_key.json` (posted after the audit labels are scored).
"""


def freeze_check(root):
    """`freeze.py --check` with the v1.2 arguments on the tree: (exit code, the first lines of what it printed).
    0 = every line of the v1.2 listing re-hashes, the listing names exactly the files of the v1.2 manifest and every
    nested SHA256SUMS verifies."""
    r = subprocess.run(["/usr/bin/python3", "-I", os.path.join(root, FREEZE), "--root", root, "--manifest", MANIFEST,
                        "--sums", SUMS, "--filled", DOC, "--template", "", "--check"],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    lines = [x.strip() for x in (r.stdout or "").splitlines() if x.strip()]
    fails = [x for x in lines if x.startswith("FAIL")] or lines
    return r.returncode, " / ".join(fails[:4])[:600]


def document_problem(root, files, posted):
    """Why the frozen tree must not be posted for its DOCUMENT or its freeze, or None. v1.2 has no template and no
    values file: the document is written with its values, so no placeholder may be left in it, and the frozen
    freeze.py must verify the v1.2 listing against the tree and the v1.2 manifest."""
    if DOC not in files or DOC not in posted:
        return f"{SUMS} does not list {DOC}, or it is withheld: the preregistration itself must be posted"
    try:
        with open(os.path.join(root, DOC), encoding="utf-8") as fh:
            text = fh.read()
    except (OSError, UnicodeDecodeError) as e:
        return f"{DOC} cannot be read ({e.__class__.__name__})"
    lines = [n for n, line in enumerate(text.splitlines(), 1) if "{{" in line.replace(DOC_TOKEN, "")]
    if lines:
        return (f"{DOC} still has a '{{{{' placeholder (line(s) {lines[:10]}): a document with unfilled values is never "
                "staged or posted")
    res = freeze_check(root)
    rc, said = res if isinstance(res, tuple) else (res, "")
    if rc != 0:
        return (f"`{FREEZE} --check` with the v1.2 arguments rc={rc}: {SUMS} does not verify on this tree (a file "
                f"changed after the freeze, the listing and {MANIFEST} disagree, or a nested SHA256SUMS fails). "
                f"The check said: {said or '(nothing)'}")
    return None


def stage(root, dst):
    """Build the exact upload set of v1.2 in `dst` (which must be empty or absent) and run every pre-publish
    check. Contacts nothing. Returns {"files", "posted", "superseded", "sums_sha256", "staged"}. A refusal leaves
    `dst` empty: a refused set must never be mistaken for an approved one."""
    if os.path.exists(dst) and os.listdir(dst):
        raise Refused(f"stage directory {dst} is not empty", 2)
    listing = read_listing(root)
    files, posted, superseded = publish_set(root)
    bad = document_problem(root, files, posted)
    if bad:
        raise Refused(bad)
    try:
        return _stage(root, dst, listing, files, posted, superseded)
    except Refused:
        for name in (os.listdir(dst) if os.path.isdir(dst) else []):
            p = os.path.join(dst, name)
            shutil.rmtree(p) if os.path.isdir(p) and not os.path.islink(p) else os.remove(p)
        raise


def _stage(root, dst, listing, files, posted, superseded):
    listed = {f: h for h, f in listing}
    for f in posted + [SUMS]:
        src = os.path.join(root, f)
        if not os.path.isfile(src) or os.path.islink(src):
            raise Refused(f"{f} is listed but is not a regular file")
        os.makedirs(os.path.dirname(os.path.join(dst, f)) or dst, exist_ok=True)
        shutil.copy2(src, os.path.join(dst, f))
    sums_sha = sha256(os.path.join(root, SUMS))
    with open(os.path.join(dst, README), "w", encoding="utf-8") as fh:
        fh.write(readme(sums_sha, files, posted, superseded))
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
        raise Refused(f"pre-publish scan: {len(hits)} hit(s), nothing is published (a file named here is not in WITHHELD "
                      f"and must be, or the match must leave it before the freeze): {shown}")
    return {"files": files, "posted": posted, "superseded": superseded, "sums_sha256": sums_sha, "staged": staged}


def git(args, cwd, capture=False):
    r = subprocess.run(["git"] + list(args), cwd=cwd, check=True, env=env_noproxy(),
                       capture_output=capture, text=True)
    return r.stdout if capture else None


def blob_sha256(clone, rev, path):
    """sha256 of the content of `path` at commit `rev` of the clone."""
    r = subprocess.run(["git", "show", "%s:%s" % (rev, path)], cwd=clone, check=True, env=env_noproxy(),
                       capture_output=True)
    return hashlib.sha256(r.stdout).hexdigest()


def name_status(clone, args):
    """[(status letter, path)] of a `git diff ... --name-status --no-renames -z` call."""
    parts = git(["diff"] + list(args) + ["--name-status", "--no-renames", "-z"], clone, capture=True).split("\0")
    parts = parts[:-1] if parts and parts[-1] == "" else parts
    if len(parts) % 2:
        raise Refused("git name-status output cannot be read", 4)
    return [(parts[i], parts[i + 1]) for i in range(0, len(parts), 2)]


def pushed_commit_is_this_freeze(clone, staged, superseded, msg):
    """True iff the head commit of the clone is the commit an earlier run of this script made for THIS listing:
    its message is exactly the message of this freeze (it carries the sha256 of the v1.2 listing and of v1.1's and
    v1.0's), it has one parent, and against that parent it only ADDS files of the staged upload set or UPDATES
    superseded files v1.1 posted whose content in the parent has the sha256 of the v1.1 listing. It deletes nothing.
    The caller has already shown that every staged file is in the clone with its staged content. Anything else that
    leaves nothing to commit stays a refusal."""
    if git(["log", "-1", "--format=%B", "HEAD"], clone, capture=True).strip() != msg.strip():
        return False
    if len(git(["rev-list", "--parents", "-1", "HEAD"], clone, capture=True).split()) != 2:
        return False
    diff = name_status(clone, ["HEAD~1", "HEAD"])
    if not diff:
        return False
    for status, path in diff:
        if path not in staged:
            return False
        if status == "A":
            continue
        if status != "M" or path not in superseded or blob_sha256(clone, "HEAD~1", path) != superseded[path]:
            return False
    return True


def publish(root, dst, tok_fn=token, api_fn=api, remote_url=None, work=None, write_result=True):
    """Stage, then: the repository must exist with v1.0 and v1.1 as posted, with tag V11_TAG and without a release
    / tag TAG; clone it, add or update the staged files as ONE new commit on the default branch, push, create the
    release. A second run after a release call that failed finds that commit already pushed and only creates the
    release (see the module text). `tok_fn`, `api_fn`, `remote_url`, `work`: injected by the tests (a fake API and a
    local bare repository)."""
    st_ = stage(root, dst)
    sums_sha, superseded = st_["sums_sha256"], st_["superseded"]
    tok = tok_fn()
    base = f"/repos/{OWNER}/{REPO}"
    st, me = api_fn("GET", "/user", tok)
    if st != 200 or me.get("login") != OWNER:
        raise Refused(f"the credential is not for {OWNER} (HTTP {st})", 4)
    st, repo = api_fn("GET", base, tok)
    if st != 200:
        raise Refused(f"repository {OWNER}/{REPO} not found (HTTP {st}); v1.2 goes to the EXISTING repository", 4)
    branch = repo["default_branch"]
    for what, path in (("release", f"{base}/releases/tags/{TAG}"), ("tag", f"{base}/git/ref/tags/{TAG}")):
        st, _ = api_fn("GET", path, tok)
        if st != 404:
            raise Refused(f"{what} {TAG} already exists or cannot be ruled out (HTTP {st}); refusing", 4)
    st, _ = api_fn("GET", f"{base}/git/ref/tags/{V11_TAG}", tok)
    if st != 200:     # the v1.1 contents of the files updated in place must stay reachable
        raise Refused(f"tag {V11_TAG} was not found (HTTP {st}): the v1.1 contents of the files v1.2 updates in place "
                      "would not stay available; refusing", 4)
    url = remote_url or f"https://github.com/{OWNER}/{REPO}.git"
    work = work or tempfile.mkdtemp(prefix="prereg_v12_clone_")
    os.makedirs(work, exist_ok=True)
    clone = os.path.join(work, "repo")
    if os.path.exists(clone):
        raise Refused(f"{clone} exists already: a clone directory is never reused", 2)
    git(["-c", "credential.helper=osxkeychain", "clone", "-q", "--branch", branch, "--single-branch", url, clone], work)
    for name, rel, want in (("v1.0", V10_SUMS, V10_SUMS_SHA256), ("v1.1", V11_SUMS, V11_SUMS_SHA256)):
        p = os.path.join(clone, rel)
        if not os.path.isfile(p) or os.path.islink(p) or sha256(p) != want:
            raise Refused(f"the repository's {rel} is not the listing posted with {name} ({want[:16]}...)", 4)
    before = git(["rev-parse", "HEAD"], clone, capture=True).strip()
    clash, updates = [], []
    for f in st_["staged"]:
        tgt = os.path.join(clone, f)
        if os.path.lexists(tgt):
            if not os.path.isfile(tgt) or os.path.islink(tgt):
                clash.append(f)
                continue
            have = sha256(tgt)
            if have == sha256(os.path.join(dst, f)):
                continue
            if f not in superseded or have != superseded[f]:
                clash.append(f)       # not a file v1.1 posted and v1.2 supersedes, or not its v1.1 content
                continue
            updates.append(f)
        os.makedirs(os.path.dirname(tgt) or clone, exist_ok=True)
        shutil.copy2(os.path.join(dst, f), tgt)
    if clash:
        raise Refused("paths of v1.2 exist in the repository with another content and are not files that v1.1 posted "
                      f"with their v1.1 content (only those are updated; nothing else is overwritten): {clash}", 4)
    git(["add", "-A"], clone)
    changed = name_status(clone, ["--cached"])
    msg = ("Freeze preregistration v1.2\n\n%s sha256 %s\n\nAdds the v1.2 file set and updates in place the files of "
           "v1.1 that v1.2 changes; their v1.1 contents stay at tag %s (%s sha256 %s). Nothing of v1.0 is changed "
           "(%s sha256 %s).\n\nCo-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>\n"
           % (SUMS.split("/")[-1], sums_sha, V11_TAG, V11_SUMS, V11_SUMS_SHA256, V10_SUMS, V10_SUMS_SHA256))
    if not changed and pushed_commit_is_this_freeze(clone, st_["staged"], superseded, msg):
        # An earlier run pushed this very commit and its release call failed (the release and the tag were just
        # seen absent). No second commit, no push: the release is created on the commit that is there.
        head = before
        before = git(["rev-parse", "HEAD~1"], clone, capture=True).strip()
    else:
        ok = all((s == "A" and p in st_["staged"] and p not in updates) or (s == "M" and p in updates) for s, p in changed)
        if not changed or not ok or sorted(p for s, p in changed if s == "M") != sorted(updates):
            raise Refused("the commit would not be additions of new files plus updates of the superseded files v1.1 "
                          f"posted ({len(changed)} change(s))", 4)
        noreply = "%d+%s@users.noreply.github.com" % (me["id"], OWNER)
        git(["-c", "user.name=" + OWNER, "-c", "user.email=" + noreply, "commit", "-q", "-m", msg], clone)
        head = git(["rev-parse", "HEAD"], clone, capture=True).strip()
        if git(["rev-parse", "HEAD~1"], clone, capture=True).strip() != before:
            raise Refused("the new commit is not a direct child of the repository's head", 4)
        git(["-c", "credential.helper=osxkeychain", "push", "-q", "origin", f"HEAD:{branch}"], clone)   # fast-forward only
    done = name_status(clone, [before, head])
    added, updated = sorted(p for s, p in done if s == "A"), sorted(p for s, p in done if s == "M")
    if len(added) + len(updated) != len(done):
        raise Refused(f"the commit {head} does more than add and update files", 4)
    st, rel = api_fn("POST", base + "/releases", tok,
                     {"tag_name": TAG, "target_commitish": head, "name": "Preregistration v1.2 (frozen)",
                      "body": "sha256 of %s: %s\n\nCommit %s (parent %s). Files that v1.2 changes are updated in place in "
                              "this commit; their v1.1 contents stay at tag %s (sha256 of %s %s). Preregistration v1.0 is "
                              "unchanged: sha256 of %s %s, release prereg-v1.0."
                              % (SUMS, sums_sha, head, before, V11_TAG, V11_SUMS, V11_SUMS_SHA256, V10_SUMS, V10_SUMS_SHA256)})
    if st != 201:
        raise Refused(f"the commit {head} was pushed but the release was not created (HTTP {st}: {rel.get('message')}); "
                      "run --publish again: it creates the release on that commit and writes the result file "
                      "(never write that file by hand)", 4)
    out = {"repo": f"https://github.com/{OWNER}/{REPO}", "tag": TAG, "commit": head, "parent": before,
           "release_url": rel.get("html_url"), "release_created_at": rel["created_at"],
           "release_published_at": rel.get("published_at"), RESULT_KEY: sums_sha,
           "files_listed": len(st_["files"]), "files_posted": len(st_["posted"]),
           "withheld": sorted(set(st_["files"]) - set(st_["posted"])),
           "files_added": len(added), "updated_in_place": updated}
    if write_result:
        with open(os.path.join(root, RESULT), "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
    return out


def main(argv=None, **inject):
    ap = argparse.ArgumentParser(description="publish PREREG v1.2 to the existing repository (after the freeze)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--stage", metavar="DIR", default=None, help="build the exact upload set in DIR; contacts nothing")
    g.add_argument("--dry-run", action="store_true", help="--stage into a temporary directory; contacts nothing")
    g.add_argument("--publish", action="store_true")
    ap.add_argument("--root", default=ROOT, help="the routeprog tree (tests: a temporary copy)")
    a = ap.parse_args(argv)
    try:
        if not a.publish:
            dst = a.stage or tempfile.mkdtemp(prefix="prereg_v12_stage_")
            s = stage(a.root, dst)
            print("staged %d of %d listed files (+%s, %s) in %s; nothing was contacted"
                  % (len(s["posted"]), len(s["files"]), SUMS.split("/")[-1], README, dst))
            print("withheld:", sorted(set(s["files"]) - set(s["posted"])))
            print("listed again and posted by v1.1 (updated in place where the content differs):", sorted(s["superseded"]))
            print("pre-publish scans: 0 hits in %d files" % len(s["staged"]))
            print(SUMS.split("/")[-1], "sha256", s["sums_sha256"])
            return 0
        out = publish(a.root, tempfile.mkdtemp(prefix="prereg_v12_stage_"), **inject)
        print(json.dumps(out, indent=1))
        print("release created_at", out["release_created_at"])
        return 0
    except Refused as e:
        print(f"RP_PUBLISH_V12_REFUSED: {e}", file=sys.stderr)
        return e.code


if __name__ == "__main__":
    sys.exit(main())
