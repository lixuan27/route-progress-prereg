"""Tests of prereg/freeze.py. Run from routeprog/: /usr/bin/python3 -m pytest -q tests/test_freeze.py

Every test works on a temporary tree (pytest tmp_path); the real routeprog/ tree is only read.
"""
import hashlib
import os
import re
import shutil
import stat
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "prereg"))
import freeze as F  # noqa: E402

FREEZE_PY = os.path.join(ROOT, "prereg", "freeze.py")
SUMLINE = re.compile(r"^[0-9a-f]{64}  \S")

TEMPLATE = (
    "# Prereg test\n"
    "- Placeholders of the form `{{...}}` are filled before freezing.\n"
    "\n"
    "| File | sha256 |\n"
    "|---|---|\n"
    "| data/a.txt | {{A_SHA}} |\n"
    "\n"
    "Rule `data/b.txt` (rule x, sha256 {{B_SHA}}); version {{VER}}; again {{VER}}.\n"
)
FILL = (
    "HASHED = {'A_SHA': 'data/a.txt', 'B_SHA': 'data/b.txt'}\n"
    "LITERAL = {'VER': '0.9.1'}\n"
)
MANIFEST = (
    "# test manifest\n"
    "\n"
    "prereg/PREREG_v1.0.filled.md\n"
    "prereg/PREREG_v1.0.md      # template\n"
    "./prereg/fill_prereg.py\n"
    "prereg/freeze_manifest.txt\n"
    "data/a.txt\n"
    "data/b.txt\n"
    "data/sub/c.bin\n"
)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def write(root, rel, data):
    p = os.path.join(str(root), rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as f:
        f.write(data if isinstance(data, bytes) else data.encode("utf-8"))
    return p


def read(root, rel):
    with open(os.path.join(str(root), rel), "rb") as f:
        return f.read()


def fill(root, template=TEMPLATE, overrides=None):
    vals = {"A_SHA": sha(read(root, "data/a.txt")), "B_SHA": sha(read(root, "data/b.txt")),
            "VER": "0.9.1"}
    vals.update(overrides or {})
    text = template
    for k, v in vals.items():
        if v is not None:
            text = text.replace("{{%s}}" % k, v)
    write(root, "prereg/PREREG_v1.0.filled.md", text)


@pytest.fixture
def tree(tmp_path):
    write(tmp_path, "data/a.txt", "alpha\n")
    write(tmp_path, "data/b.txt", "beta\n")
    write(tmp_path, "data/sub/c.bin", bytes(range(256)))
    write(tmp_path, "prereg/PREREG_v1.0.md", TEMPLATE)
    write(tmp_path, "prereg/fill_prereg.py", FILL)
    write(tmp_path, "prereg/freeze_manifest.txt", MANIFEST)
    fill(tmp_path)
    return tmp_path


def run_cli(root, *args):
    r = subprocess.run([sys.executable, "-I", FREEZE_PY, "--root", str(root)] + list(args),
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    return r.returncode, r.stdout


def last_sha(out):
    line = [x for x in out.splitlines() if x.startswith("FREEZE_SHA256SUMS sha256 ")][-1]
    return line.split()[-1]


def listed(root):
    return F.parse_manifest(read(root, "prereg/freeze_manifest.txt").decode("utf-8"))


def snapshot(root, paths):
    out = {}
    for p in paths:
        st = os.stat(os.path.join(str(root), p))
        out[p] = (read(root, p), st.st_mtime_ns, st.st_ino, stat.S_IMODE(st.st_mode))
    return out


# ----------------------------------------------------------------------------------------------
# Manifest parsing
# ----------------------------------------------------------------------------------------------

def test_parse_manifest_comments_blanks_and_normalisation():
    got = F.parse_manifest("# head\n\n  a/b.txt  \n./c/d.py # inline\n#x/y\ne//f.md\n")
    assert got == ["a/b.txt", "c/d.py", "e/f.md"]


@pytest.mark.parametrize("bad", [
    "/abs/path.txt\n",
    "../v6/PLAN_v6.md\n",
    "a/../../b\n",
    "a.txt\nA.TXT\n",                     # duplicate (case-insensitive file systems)
    "a.txt\n./a.txt\n",                   # duplicate after normalisation
    "prereg/FREEZE_SHA256SUMS\n",
    "prereg/freeze_record.md\n",
    "# nothing\n\n",
])
def test_parse_manifest_refusals(bad):
    with pytest.raises(F.FreezeError):
        F.parse_manifest(bad)


def test_real_starter_manifest_parses():
    paths = F.parse_manifest(read(ROOT, "prereg/freeze_manifest.txt").decode("utf-8"))
    for must in ("prereg/PREREG_v1.0.filled.md", "s0/milestones/gsm8k_test_milestones.jsonl",
                 "s0/data/SHA256SUMS", "prereg/context/PLAN_v6_public.md",
                 "s0/data/tokenizer_sha256.txt", "src/rp_cert.py"):
        assert must in paths
    assert all(not p.startswith("..") for p in paths)


# ----------------------------------------------------------------------------------------------
# Freeze output
# ----------------------------------------------------------------------------------------------

def test_freeze_writes_sorted_sha256sum_listing(tree):
    rc, out = run_cli(tree)
    assert rc == 0, out
    data = read(tree, "prereg/FREEZE_SHA256SUMS")
    lines = data.decode("utf-8").splitlines()
    paths = [ln.split("  ", 1)[1] for ln in lines]
    assert paths == sorted(listed(tree)) and len(paths) == 7
    for ln in lines:
        hx, p = ln.split("  ", 1)
        assert hx == sha(read(tree, p))
    assert last_sha(out) == sha(data)
    tool = shutil.which("sha256sum")
    cmd = [tool, "-c", "prereg/FREEZE_SHA256SUMS"] if tool else \
        ["shasum", "-a", "256", "-c", "prereg/FREEZE_SHA256SUMS"]
    assert subprocess.run(cmd, cwd=str(tree), stdout=subprocess.PIPE).returncode == 0


def test_rerun_is_identical_and_different_listing_needs_force(tree):
    rc, out1 = run_cli(tree)
    assert rc == 0
    first = read(tree, "prereg/FREEZE_SHA256SUMS")
    rc, out2 = run_cli(tree)
    assert rc == 0 and "unchanged" in out2 and read(tree, "prereg/FREEZE_SHA256SUMS") == first
    write(tree, "data/sub/c.bin", b"changed")
    rc, out3 = run_cli(tree)
    assert rc == 1 and "REFUSED" in out3 and read(tree, "prereg/FREEZE_SHA256SUMS") == first
    rc, out4 = run_cli(tree, "--force")
    assert rc == 0 and read(tree, "prereg/FREEZE_SHA256SUMS") != first


def test_dry_run_writes_nothing(tree):
    before = sorted(os.listdir(os.path.join(str(tree), "prereg")))
    rc, out = run_cli(tree, "--dry-run")
    assert rc == 0 and "nothing written" in out
    assert sorted(os.listdir(os.path.join(str(tree), "prereg"))) == before
    listing = "".join(ln + "\n" for ln in out.splitlines() if SUMLINE.match(ln))
    assert last_sha(out) == sha(listing.encode("utf-8"))


def test_missing_listed_file_refused(tree):
    os.remove(os.path.join(str(tree), "data/b.txt"))
    rc, out = run_cli(tree)
    assert rc == 1 and "missing: data/b.txt" in out
    assert not os.path.exists(os.path.join(str(tree), "prereg/FREEZE_SHA256SUMS"))


def test_freeze_outputs_in_manifest_refused(tree):
    for extra in ("prereg/FREEZE_SHA256SUMS", "prereg/FREEZE_RECORD.md"):
        write(tree, extra, "x\n")
        write(tree, "prereg/freeze_manifest.txt", MANIFEST + extra + "\n")
        rc, out = run_cli(tree)
        assert rc == 1 and "freeze output" in out
        assert read(tree, extra) == b"x\n"


def test_symlink_leaving_root_refused(tree, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside")
    write(outside, "secret.txt", "s\n")
    os.symlink(os.path.join(str(outside), "secret.txt"), os.path.join(str(tree), "data/link.txt"))
    write(tree, "prereg/freeze_manifest.txt", MANIFEST + "data/link.txt\n")
    rc, out = run_cli(tree)
    assert rc == 1 and "resolves outside" in out


# ----------------------------------------------------------------------------------------------
# Placeholder refusal and stale fills
# ----------------------------------------------------------------------------------------------

def test_doc_token_allowed_placeholder_refused(tree):
    assert F.placeholder_lines("a `{{...}}` b\n") == []
    assert F.placeholder_lines("x\n{{A_SHA}}\n") == [2]
    assert F.placeholder_lines("{{lower}}\n") == [1]
    assert F.placeholder_lines("unclosed {{ here\n") == [1]
    fill(tree, overrides={"VER": None})                 # leave {{VER}} unfilled
    rc, out = run_cli(tree)
    assert rc == 1 and "still contains '{{'" in out
    assert not os.path.exists(os.path.join(str(tree), "prereg/FREEZE_SHA256SUMS"))


def test_filled_file_must_be_listed(tree):
    write(tree, "prereg/freeze_manifest.txt",
          MANIFEST.replace("prereg/PREREG_v1.0.filled.md\n", ""))
    rc, out = run_cli(tree)
    assert rc == 1 and "not in the manifest" in out


def test_stale_hash_in_fill_refused(tree):
    write(tree, "data/b.txt", "beta, edited after filling\n")
    rc, out = run_cli(tree)
    assert rc == 1 and "B_SHA" in out and "fill_prereg" in out


def test_template_edited_after_fill_refused(tree):
    write(tree, "prereg/PREREG_v1.0.md", TEMPLATE.replace("again", "and again"))
    rc, out = run_cli(tree)
    assert rc == 1 and "not a fill of the current" in out


def test_inconsistent_repeated_key_refused(tree):
    text = read(tree, "prereg/PREREG_v1.0.filled.md").decode("utf-8")
    write(tree, "prereg/PREREG_v1.0.filled.md", text.replace("again 0.9.1", "again 0.9.2"))
    rc, out = run_cli(tree)
    assert rc == 1 and "two different values" in out


def test_table_row_not_in_manifest_refused(tree):
    write(tree, "prereg/freeze_manifest.txt", MANIFEST.replace("data/a.txt\n", ""))
    rc, out = run_cli(tree)
    assert rc == 1 and "frozen-file row data/a.txt is not in the manifest" in out


def test_inline_citations(tree):
    a = sha(read(tree, "data/a.txt"))
    paths = set(listed(tree))
    write(tree, "prereg/x.md", "dir `data/` (sha256 %s)\nseed; `data/b.txt` x; items sha256 %s\n"
          % ("0" * 64, "0" * 64))
    F.check_filled(str(tree), "prereg/x.md", None, paths | {"prereg/x.md"})    # nothing matched
    write(tree, "prereg/x.md", "`data/a.txt` (rule y, sha256 %s)\n" % a)
    notes = F.check_filled(str(tree), "prereg/x.md", None, paths | {"prereg/x.md"})
    assert "0 table-row and 1 inline" in notes[-1]
    write(tree, "prereg/x.md", "`data/a.txt`, sha256 %s\n" % ("f" * 64))
    with pytest.raises(F.FreezeError, match="cited with sha256"):
        F.check_filled(str(tree), "prereg/x.md", None, paths | {"prereg/x.md"})
    write(tree, "prereg/x.md", "`data/gone.txt` (sha256 %s)\n" % a)
    with pytest.raises(F.FreezeError, match="does not exist"):
        F.check_filled(str(tree), "prereg/x.md", None, paths | {"prereg/x.md"})


def test_match_template_values():
    vals = F.match_template("a {{X}} b {{Y}} c {{X}}", "a 1 b two words c 1")
    assert vals == {"X": "1", "Y": "two words"}
    with pytest.raises(F.FreezeError):
        F.match_template("a {{X}} b", "A 1 b")


# ----------------------------------------------------------------------------------------------
# --check
# ----------------------------------------------------------------------------------------------

def test_check_detects_one_byte_change(tree):
    rc, out = run_cli(tree)
    assert rc == 0
    posted = last_sha(out)
    rc, out = run_cli(tree, "--check", "--expect", posted)
    assert rc == 0 and "OK: 7 of 7" in out
    orig = read(tree, "data/sub/c.bin")
    flipped = bytearray(orig)
    flipped[100] ^= 0x01                                    # one bit of one byte
    write(tree, "data/sub/c.bin", bytes(flipped))
    rc, out = run_cli(tree, "--check")
    assert rc == 1 and "FAIL mismatch  data/sub/c.bin" in out
    write(tree, "data/sub/c.bin", orig)
    assert run_cli(tree, "--check")[0] == 0
    rc, out = run_cli(tree, "--check", "--expect", "0" * 64)
    assert rc == 1 and "expected" in out


def test_check_detects_missing_file_and_manifest_drift(tree):
    assert run_cli(tree)[0] == 0
    os.rename(os.path.join(str(tree), "data/b.txt"), os.path.join(str(tree), "data/b.moved"))
    rc, out = run_cli(tree, "--check")
    assert rc == 1 and "FAIL missing   data/b.txt" in out
    os.rename(os.path.join(str(tree), "data/b.moved"), os.path.join(str(tree), "data/b.txt"))
    write(tree, "data/new.txt", "n\n")
    sums_before = read(tree, "prereg/FREEZE_SHA256SUMS")
    write(tree, "prereg/freeze_manifest.txt", MANIFEST + "data/new.txt\n")
    rc, out = run_cli(tree, "--check")
    assert rc == 1 and "not hashed: data/new.txt" in out
    assert read(tree, "prereg/FREEZE_SHA256SUMS") == sums_before     # --check never writes


def test_check_rejects_malformed_or_unsorted_listing(tree):
    assert run_cli(tree)[0] == 0
    p = os.path.join(str(tree), "prereg/FREEZE_SHA256SUMS")
    lines = read(tree, "prereg/FREEZE_SHA256SUMS").decode("utf-8").splitlines(True)
    os.chmod(p, 0o644)
    write(tree, "prereg/FREEZE_SHA256SUMS", "".join(reversed(lines)))
    rc, out = run_cli(tree, "--check")
    assert rc == 1 and "not sorted" in out
    write(tree, "prereg/FREEZE_SHA256SUMS", "nonsense\n")
    assert run_cli(tree, "--check")[0] == 1
    os.remove(p)
    rc, out = run_cli(tree, "--check")
    assert rc == 1 and "does not exist" in out


# ----------------------------------------------------------------------------------------------
# The tool never modifies listed files
# ----------------------------------------------------------------------------------------------

def test_never_modifies_listed_files(tree):
    paths = listed(tree)
    for p in paths:                                         # read-only: any write would raise
        os.chmod(os.path.join(str(tree), p), 0o444)
    before = snapshot(tree, paths)
    for args in ((), ("--dry-run",), ("--check",), ()):
        rc, out = run_cli(tree, *args)
        assert rc == 0, (args, out)
        assert snapshot(tree, paths) == before
    write(tree, "data/new.txt", "n\n")                       # a refused run touches nothing either
    os.chmod(os.path.join(str(tree), "prereg/freeze_manifest.txt"), 0o644)
    write(tree, "prereg/freeze_manifest.txt", MANIFEST + "data/new.txt\ndata/absent.txt\n")
    os.chmod(os.path.join(str(tree), "prereg/freeze_manifest.txt"), 0o444)
    paths2 = listed(tree)[:-1]
    before2 = snapshot(tree, paths2)
    rc, out = run_cli(tree, "--force")
    assert rc == 1 and "missing: data/absent.txt" in out
    assert snapshot(tree, paths2) == before2
    leftovers = [n for n in os.listdir(os.path.join(str(tree), "prereg")) if ".tmp." in n]
    assert leftovers == []


# ----------------------------------------------------------------------------------------------
# Nested SHA256SUMS listings (rule 5)
# ----------------------------------------------------------------------------------------------

def nested_tree(tree, extra_lines=""):
    """Add s0/pack/SHA256SUMS (listed in the manifest) pinning files the manifest does not name:
    one beside the listing, one in a subdirectory, one through '../..', one root-relative."""
    write(tree, "s0/pack/x.json", "{}\n")
    write(tree, "s0/pack/sub/y.bin", b"\x00\x01\x02")
    write(tree, "tests/t.py", "pass\n")
    write(tree, "data/rl/z.parquet", b"PAR1")
    body = ("%s  x.json\n" % sha(b"{}\n")
            + "%s *sub/y.bin\n" % sha(b"\x00\x01\x02")
            + "%s  ../../tests/t.py\n" % sha(b"pass\n")
            + "%s  data/rl/z.parquet\n" % sha(b"PAR1")
            + extra_lines)
    write(tree, "s0/pack/SHA256SUMS", body)
    write(tree, "prereg/freeze_manifest.txt", MANIFEST + "s0/pack/SHA256SUMS\n")
    return tree


def test_nested_listing_correct_passes(tree):
    nested_tree(tree)
    rc, out = run_cli(tree)
    assert rc == 0, out
    assert "nested SHA256SUMS: 1 listings, 4 lines verified" in out
    rc, out = run_cli(tree, "--check")
    assert rc == 0, out
    assert "nested SHA256SUMS: 1 listings, 4 lines verified" in out


def test_nested_listing_stale_line_refused(tree):
    nested_tree(tree)
    write(tree, "tests/t.py", "pass  # edited after the listing was made\n")
    rc, out = run_cli(tree)
    assert rc == 1 and "REFUSED" in out
    assert "s0/pack/SHA256SUMS line 3: mismatch: ../../tests/t.py" in out
    assert not os.path.exists(str(tree / "prereg/FREEZE_SHA256SUMS"))
    rc, out = run_cli(tree, "--dry-run")
    assert rc == 1 and "s0/pack/SHA256SUMS line 3" in out


def test_nested_listing_missing_file_refused(tree):
    nested_tree(tree)
    os.remove(str(tree / "s0/pack/sub/y.bin"))
    rc, out = run_cli(tree)
    assert rc == 1 and "s0/pack/SHA256SUMS line 2: missing file: 'sub/y.bin'" in out
    assert not os.path.exists(str(tree / "prereg/FREEZE_SHA256SUMS"))


def test_nested_listing_path_escaping_root_refused(tree, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside")
    write(outside, "secret.txt", "outside\n")
    up = os.path.relpath(str(outside / "secret.txt"), str(tree / "s0/pack")).replace(os.sep, "/")
    assert up.startswith("../../../")
    nested_tree(tree, "%s  %s\n" % (sha(b"outside\n"), up))
    rc, out = run_cli(tree)
    assert rc == 1 and "s0/pack/SHA256SUMS line 5: path leaves routeprog/" in out
    assert not os.path.exists(str(tree / "prereg/FREEZE_SHA256SUMS"))
    # absolute path, and a symlink inside the tree that points outside
    nested_tree(tree, "%s  %s\n" % (sha(b"outside\n"), str(outside / "secret.txt")))
    rc, out = run_cli(tree)
    assert rc == 1 and "s0/pack/SHA256SUMS line 5: absolute path not allowed" in out
    os.symlink(str(outside / "secret.txt"), str(tree / "s0/pack/link.txt"))
    nested_tree(tree, "%s  link.txt\n" % sha(b"outside\n"))
    rc, out = run_cli(tree)
    assert rc == 1 and "s0/pack/SHA256SUMS line 5: resolves outside routeprog/" in out
    assert not os.path.exists(str(tree / "prereg/FREEZE_SHA256SUMS"))


def test_nested_listing_malformed_or_empty_refused(tree):
    nested_tree(tree, "not a sum line\n")
    rc, out = run_cli(tree)
    assert rc == 1 and "s0/pack/SHA256SUMS line 5: malformed" in out
    write(tree, "s0/pack/SHA256SUMS", "# nothing\n\n")
    rc, out = run_cli(tree)
    assert rc == 1 and "s0/pack/SHA256SUMS: lists no file" in out


def test_check_detects_stale_nested_listing_after_freeze(tree):
    nested_tree(tree)
    rc, out = run_cli(tree)
    assert rc == 0, out
    posted = last_sha(out)
    write(tree, "s0/pack/x.json", "{\"changed\": 1}\n")      # not itself in FREEZE_SHA256SUMS
    rc, out = run_cli(tree, "--check", "--expect", posted)
    assert rc == 1
    assert "FAIL nested    s0/pack/SHA256SUMS line 1: mismatch: x.json" in out
    assert last_sha(out) == posted                              # the listing itself is untouched


def test_file_not_named_sha256sums_is_not_parsed(tree):
    write(tree, "s0/pack/MY_SHA256SUMS.txt", "garbage\n")
    write(tree, "prereg/freeze_manifest.txt", MANIFEST + "s0/pack/MY_SHA256SUMS.txt\n")
    rc, out = run_cli(tree)
    assert rc == 0, out
    assert "nested SHA256SUMS: 0 listings, 0 lines verified" in out


def test_nested_listing_name_in_other_letter_case_is_still_verified(tree):
    """On a case-insensitive file system 'sha256sums' in the manifest opens the same listing; it
    must not slip past rule 5."""
    nested_tree(tree)
    os.rename(str(tree / "s0/pack/SHA256SUMS"), str(tree / "s0/pack/sha256sums"))
    write(tree, "prereg/freeze_manifest.txt", MANIFEST + "s0/pack/sha256sums\n")
    rc, out = run_cli(tree, "--dry-run")
    assert rc == 0 and "nested SHA256SUMS: 1 listings, 4 lines verified" in out, out
    write(tree, "s0/pack/x.json", "{\"changed\": 1}\n")
    rc, out = run_cli(tree, "--dry-run")
    assert rc == 1 and "s0/pack/sha256sums line 1: mismatch: x.json" in out


def test_real_nested_listings_verify():
    """The real tree, read only: every nested listing of the real manifest is current."""
    paths = F.parse_manifest(read(ROOT, "prereg/freeze_manifest.txt").decode("utf-8"))
    errors, n_list, n_lines = F.verify_nested_listings(ROOT, paths)
    assert errors == [], "\n".join(errors)
    assert n_list == sum(1 for p in paths if os.path.basename(p) == "SHA256SUMS"
                         and os.path.isfile(os.path.join(ROOT, p)))


# ----------------------------------------------------------------------------------------------
# Dry run against a temporary copy of the real project
# ----------------------------------------------------------------------------------------------

def copy_real_tree(dst):
    """Copy into dst every existing file of the real manifest, the template and fill script,
    every file fill_prereg hashes, every file the template cites in backticks and every file a
    nested SHA256SUMS of the manifest names."""
    real_paths = F.parse_manifest(read(ROOT, "prereg/freeze_manifest.txt").decode("utf-8"))
    present = [p for p in real_paths if os.path.isfile(os.path.join(ROOT, p))]
    needed = set(present) | {"prereg/PREREG_v1.0.md", "prereg/fill_prereg.py"}
    hashed = F.load_hashed_map(ROOT)
    needed |= set(rel for rel in hashed.values() if os.path.isfile(os.path.join(ROOT, rel)))
    template = read(ROOT, "prereg/PREREG_v1.0.md").decode("utf-8")
    for cited in set(re.findall(r"`([^`\s]+)`", template)):
        try:
            rel = F.normalize_rel(cited)
        except F.FreezeError:
            continue
        if os.path.isfile(os.path.join(ROOT, rel)):
            needed.add(rel)
    for lp in present:                      # files pinned through nested SHA256SUMS (rule 5)
        if os.path.basename(lp) != F.NESTED_NAME:
            continue
        for line in read(ROOT, lp).decode("utf-8").splitlines():
            m = F._SUMLINE.match(line)
            if not m:
                continue
            try:
                full = F.resolve_nested(ROOT, lp, m.group(2))
            except F.FreezeError:
                continue
            needed.add(os.path.relpath(full, ROOT).replace(os.sep, "/"))
    for p in sorted(needed):
        os.makedirs(os.path.dirname(str(dst / p)), exist_ok=True)
        shutil.copy2(os.path.join(ROOT, p), str(dst / p))
    real_before = {p: sha(read(ROOT, p)) for p in sorted(needed)}
    return real_paths, present, hashed, needed, real_before


def run_fill(copy):
    return subprocess.run([sys.executable, "-I", str(copy / "prereg/fill_prereg.py")],
                          cwd=str(copy), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          universal_newlines=True)


def test_dry_run_on_temporary_copy_of_real_tree(tmp_path):
    """The real file set as it is now: fill in the copy, then --dry-run. Refused while the real
    tree still lacks files (placeholders stay), accepted once it is complete."""
    copy = tmp_path / "routeprog"
    real_paths, present, hashed, needed, real_before = copy_real_tree(copy)
    write(copy, "prereg/freeze_manifest.txt", "".join(p + "\n" for p in present))
    fr = run_fill(copy)
    rc, out = run_cli(copy, "--dry-run")
    if fr.returncode == 0:
        assert rc == 0, out
        listing = "".join(ln + "\n" for ln in out.splitlines() if SUMLINE.match(ln))
        assert last_sha(out) == sha(listing.encode("utf-8"))
        assert len(listing.splitlines()) == len(present)
    else:
        assert rc == 1 and "REFUSED" in out and "{{" in out, (fr.stdout, out)
    assert not os.path.exists(str(copy / "prereg/FREEZE_SHA256SUMS"))
    assert {p: sha(read(ROOT, p)) for p in sorted(needed)} == real_before


def test_full_freeze_on_completed_copy_of_real_tree(tmp_path):
    """The real file set completed with stubs (in the copy only) for files that do not exist yet
    and for placeholders fill_prereg cannot fill yet: freeze, --check, one-byte change."""
    copy = tmp_path / "routeprog"
    real_paths, present, hashed, needed, real_before = copy_real_tree(copy)
    for rel in sorted(set(real_paths) | set(hashed.values())):
        if not os.path.isfile(str(copy / rel)):
            write(copy, rel, "test stub for %s\n" % rel)
    fr = run_fill(copy)
    filled = read(copy, "prereg/PREREG_v1.0.filled.md").decode("utf-8")
    filled = F._KEY.sub(lambda m: "STUB-" + m.group(1), filled)   # keys fill_prereg lacks
    write(copy, "prereg/PREREG_v1.0.filled.md", filled)
    rc, out = run_cli(copy)
    assert rc == 0, (fr.stdout, out)
    sums = read(copy, "prereg/FREEZE_SHA256SUMS")
    assert len(sums.decode("utf-8").splitlines()) == len(real_paths)
    assert last_sha(out) == sha(sums)
    rc, out = run_cli(copy, "--check", "--expect", sha(sums))
    assert rc == 0, out
    target = copy / "src/rp_cert.py"
    data = bytearray(read(copy, "src/rp_cert.py"))
    data[len(data) // 2] ^= 0x20
    os.chmod(str(target), 0o644)
    write(copy, "src/rp_cert.py", bytes(data))
    rc, out = run_cli(copy, "--check", "--expect", sha(sums))
    assert rc == 1 and "FAIL mismatch  src/rp_cert.py" in out
    assert {p: sha(read(ROOT, p)) for p in sorted(needed)} == real_before
    assert not os.path.exists(os.path.join(ROOT, "prereg", "FREEZE_SHA256SUMS"))
