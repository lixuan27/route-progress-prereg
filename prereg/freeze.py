#!/usr/bin/env python3
"""Freeze the preregistration: hash every file named in prereg/freeze_manifest.txt into
prereg/FREEZE_SHA256SUMS and print that file's own sha256 (the value the user posts publicly).

Run from anywhere (standard library only, Python >= 3.9):
    /usr/bin/python3 -I prereg/freeze.py              # validate, then write FREEZE_SHA256SUMS
    /usr/bin/python3 -I prereg/freeze.py --dry-run    # validate and print, write nothing
    /usr/bin/python3 -I prereg/freeze.py --check      # verify an existing FREEZE_SHA256SUMS
    /usr/bin/python3 -I prereg/freeze.py --check --expect <sha256 of FREEZE_SHA256SUMS as posted>

Manifest: one path per line, relative to routeprog/; blank lines and '#' comments (whole line, or
after whitespace) are ignored. Absolute paths, '..' components, duplicates and the two freeze
outputs themselves (FREEZE_SHA256SUMS, FREEZE_RECORD.md) are refused.

Before writing, the tool refuses (exit 1) unless
  1. every listed path is a regular file inside routeprog/;
  2. the filled preregistration (default prereg/PREREG_v1.0.filled.md) is listed and contains no
     '{{' placeholder (the literal documentation token '{{...}}' is allowed);
  3. if the template (default prereg/PREREG_v1.0.md) exists, the filled file is an instance of the
     current template (same text outside the placeholders, one value per key) and every key that
     prereg/fill_prereg.py maps to a file (HASHED) carries that file's current sha256;
  4. every markdown table row '| path ... | <sha256> |' and every inline citation
     '`path` ... sha256 <hex>' (at most 40 characters apart, no ';' or backtick between; a
     directory is skipped) in the filled file matches the file's current sha256, and every
     such table-row path is listed in the manifest;
  5. every listed file whose basename is SHA256SUMS, in any letter case (a nested listing that
     pins files the manifest does not name one by one) verifies line by line: each
     '<sha256>  <path>' line is
     re-hashed against the file it names. The path is taken relative to the listing's own
     directory; if no file is there, relative to routeprog/ (s0/rl_recipe/SHA256SUMS is written
     that way). '..' segments are allowed here (s0/audit_v2/SHA256SUMS names ../../tests/... and
     ../../cluster/...), but the resolved path must stay inside routeprog/. A mismatch, a missing
     file, a path leaving routeprog/ or a malformed line is refused, naming listing and line;
  6. two hashing passes over the listed files agree (nothing changed while hashing);
  7. an existing FREEZE_SHA256SUMS is identical (then nothing is written) or --force is given.

FREEZE_SHA256SUMS: '<sha256>  <path>' per line (sha256sum format), paths relative to routeprog/,
sorted by path (byte order). It is written atomically through a temporary file in prereg/; the
tool opens no listed file for writing. --check re-hashes every line (exit 1 on any mismatch,
missing file, malformed or unsorted line, or disagreement with the manifest), applies rule 5 to
every nested SHA256SUMS that FREEZE_SHA256SUMS or the manifest lists, and never writes. (Rule 5
needs the files the nested listings name, so --check passes only on a complete tree, not on a
public copy from which files were withheld.)
"""
import argparse
import hashlib
import importlib.util
import os
import posixpath
import re
import sys

ROOT_DEFAULT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = "prereg/freeze_manifest.txt"
SUMS = "prereg/FREEZE_SHA256SUMS"
RECORD = "prereg/FREEZE_RECORD.md"
FILLED = "prereg/PREREG_v1.0.filled.md"
TEMPLATE = "prereg/PREREG_v1.0.md"
FILL_SCRIPT = "prereg/fill_prereg.py"

DOC_TOKEN = "{{...}}"                       # literal mention of the placeholder syntax
_KEY = re.compile(r"\{\{([A-Za-z0-9_]+)\}\}")
_HEX = re.compile(r"^[0-9a-f]{64}$")
_SUMLINE = re.compile(r"^([0-9a-f]{64}) [ *](.+)$")
_TABLE_ROW = re.compile(r"^\|\s*`?([^|`\s]+)`?[^|]*\|\s*([0-9a-f]{64})\s*\|\s*$")
_INLINE = re.compile(r"`([^`\s]+)`[^`\n;]{0,40}?sha256[:\s]+([0-9a-f]{64})")


class FreezeError(Exception):
    pass


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


# ----------------------------------------------------------------------------------------------
# Manifest
# ----------------------------------------------------------------------------------------------

def normalize_rel(raw):
    """Return the normalized relative POSIX path, or raise FreezeError."""
    p = raw.strip().replace("\\", "/")
    if not p:
        raise FreezeError("empty path")
    if p.startswith("/") or re.match(r"^[A-Za-z]:", p):
        raise FreezeError("absolute path not allowed: %r" % raw)
    if ".." in p.split("/"):
        raise FreezeError("'..' not allowed (copy the file under routeprog/ first): %r" % raw)
    n = posixpath.normpath(p)
    if n in (".", "") or n.startswith("../"):
        raise FreezeError("not a file path: %r" % raw)
    return n


def parse_manifest(text):
    """Manifest text -> list of normalized relative paths (order kept). Raises FreezeError."""
    out, seen, errors = [], {}, []
    for no, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        s = re.split(r"\s+#", s, maxsplit=1)[0].strip()
        try:
            p = normalize_rel(s)
        except FreezeError as e:
            errors.append("manifest line %d: %s" % (no, e))
            continue
        key = p.lower()
        if key in (SUMS.lower(), RECORD.lower()):
            errors.append("manifest line %d: %s is a freeze output and cannot be hashed" % (no, p))
            continue
        if key in seen:
            errors.append("manifest line %d: duplicate of line %d (%s)" % (no, seen[key], p))
            continue
        seen[key] = no
        out.append(p)
    if errors:
        raise FreezeError("\n".join(errors))
    if not out:
        raise FreezeError("manifest lists no file")
    return out


def check_listed_files(root, paths):
    """Every path must be a regular file whose real path lies inside root."""
    real_root = os.path.realpath(root)
    errors = []
    for p in paths:
        full = os.path.join(root, p)
        if not os.path.exists(full):
            errors.append("missing: %s" % p)
        elif not os.path.isfile(full):
            errors.append("not a regular file: %s" % p)
        else:
            rp = os.path.realpath(full)
            if os.path.commonpath([rp, real_root]) != real_root:
                errors.append("resolves outside %s: %s -> %s" % (root, p, rp))
    if errors:
        raise FreezeError("\n".join(errors))


# ----------------------------------------------------------------------------------------------
# Nested SHA256SUMS listings
# ----------------------------------------------------------------------------------------------

NESTED_NAME = "SHA256SUMS"


def _inside(real_root, full):
    rp = os.path.realpath(full)
    return os.path.commonpath([rp, real_root]) == real_root


def resolve_nested(root, listing_rel, raw):
    """Full path of the file a nested-listing line names, or raise FreezeError.
    Tried relative to the listing's directory, then relative to root; both the lexical and the
    real (symlink-resolved) path must lie inside root."""
    p = raw.replace("\\", "/")
    if not p.strip():
        raise FreezeError("empty path")
    if p.startswith("/") or re.match(r"^[A-Za-z]:", p):
        raise FreezeError("absolute path not allowed: %r" % raw)
    real_root = os.path.realpath(root)
    for i, base in enumerate((posixpath.dirname(listing_rel), "")):
        rel = posixpath.normpath(posixpath.join(base, p))
        if rel == ".." or rel.startswith("../") or rel in (".", ""):
            if i == 0:
                raise FreezeError("path leaves routeprog/: %r" % raw)
            continue
        full = os.path.join(root, rel)
        if os.path.lexists(full) and not _inside(real_root, full):
            raise FreezeError("resolves outside routeprog/: %r" % raw)
        if os.path.isfile(full):
            return full
    raise FreezeError("missing file: %r" % raw)


def verify_nested_listings(root, paths):
    """Verify every path in `paths` whose basename is SHA256SUMS. Returns
    (errors, listings checked, lines verified); each error names the listing and its line."""
    errors, n_list, n_ok = [], 0, 0
    for lp in sorted(set(paths)):
        if posixpath.basename(lp).upper() != NESTED_NAME:
            continue                        # any letter case: macOS file names are case-insensitive
        full = os.path.join(root, lp)
        if not os.path.isfile(full):
            continue                        # reported by the caller as a missing listed file
        n_list += 1
        try:
            lines = open(full, "rb").read().decode("utf-8").splitlines()
        except UnicodeDecodeError as e:
            errors.append("%s: not UTF-8 (%s)" % (lp, e))
            continue
        n_here = 0
        for no, line in enumerate(lines, 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            n_here += 1
            m = _SUMLINE.match(line)
            if not m:
                errors.append("%s line %d: malformed: %r" % (lp, no, line[:80]))
                continue
            hx, raw = m.group(1), m.group(2)
            try:
                target = resolve_nested(root, lp, raw)
            except FreezeError as e:
                errors.append("%s line %d: %s" % (lp, no, e))
                continue
            cur = sha256_file(target)
            if cur != hx:
                errors.append("%s line %d: mismatch: %s listed with sha256 %s but it is now %s"
                              % (lp, no, raw, hx[:16], cur[:16]))
            else:
                n_ok += 1
        if not n_here:
            errors.append("%s: lists no file" % lp)
    return errors, n_list, n_ok


# ----------------------------------------------------------------------------------------------
# Filled preregistration
# ----------------------------------------------------------------------------------------------

def placeholder_lines(text):
    """Line numbers (1-based) that still contain '{{' once the literal '{{...}}' is removed."""
    return [no for no, line in enumerate(text.splitlines(), 1)
            if "{{" in line.replace(DOC_TOKEN, "")]


def match_template(template, filled):
    """Return {key: value} if `filled` is `template` with every {{KEY}} replaced (the same value
    for a repeated key); raise FreezeError otherwise. Linear scan, no backtracking."""
    parts = _KEY.split(template)            # literal, key, literal, key, ..., literal
    lits, keys = parts[0::2], parts[1::2]
    if not filled.startswith(lits[0]):
        raise FreezeError("filled file differs from the template before the first placeholder")
    pos, values = len(lits[0]), {}
    for i, key in enumerate(keys):
        lit = lits[i + 1]
        if i == len(keys) - 1:
            end = len(filled) - len(lit)
            if end < pos or not filled.endswith(lit):
                raise FreezeError("filled file differs from the template after {{%s}}" % key)
            val, pos = filled[pos:end], len(filled)
        else:
            if not lit:
                raise FreezeError("adjacent placeholders before {{%s}} cannot be checked" % keys[i + 1])
            j = filled.find(lit, pos)
            if j < 0:
                ctx = lit.strip().splitlines()[0][:60] if lit.strip() else repr(lit)
                raise FreezeError("filled file differs from the template after {{%s}} "
                                  "(next template text %r not found)" % (key, ctx))
            val, pos = filled[pos:j], j + len(lit)
        if key in values and values[key] != val:
            raise FreezeError("{{%s}} filled with two different values" % key)
        values[key] = val
    if not keys and filled != template:
        raise FreezeError("template has no placeholder and the filled file differs from it")
    return values


def load_hashed_map(root):
    """fill_prereg.HASHED ({KEY: relative path}) if the fill script exists, else {}."""
    path = os.path.join(root, FILL_SCRIPT)
    if not os.path.isfile(path):
        return {}
    spec = importlib.util.spec_from_file_location("_rp_fill_prereg", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)            # module level only defines constants and functions
    return dict(getattr(mod, "HASHED", {}))


def check_filled(root, filled_rel, template_rel, manifest_paths, hashed_map=None):
    """Validate the filled preregistration; return a list of human-readable OK notes."""
    full = os.path.join(root, filled_rel)
    if filled_rel not in manifest_paths:
        raise FreezeError("the filled preregistration %s is not in the manifest" % filled_rel)
    text = open(full, encoding="utf-8").read()
    errors, notes = [], []
    left = placeholder_lines(text)
    if left:
        errors.append("%s still contains '{{' on line(s) %s; run prereg/fill_prereg.py"
                      % (filled_rel, ", ".join(map(str, left[:20]))))
    tfull = os.path.join(root, template_rel) if template_rel else None
    if tfull and os.path.isfile(tfull):
        try:
            values = match_template(open(tfull, encoding="utf-8").read(), text)
        except FreezeError as e:
            errors.append("%s is not a fill of the current %s: %s; rerun prereg/fill_prereg.py"
                          % (filled_rel, template_rel, e))
            values = None
        if values is not None:
            hm = load_hashed_map(root) if hashed_map is None else hashed_map
            n_hash = 0
            for key, val in sorted(values.items()):
                if not val.strip():
                    errors.append("{{%s}} filled with an empty value" % key)
                if key in hm:
                    p = os.path.join(root, hm[key])
                    cur = sha256_file(p) if os.path.isfile(p) else None
                    if cur != val:
                        errors.append("{{%s}} = %s but sha256(%s) is now %s; rerun "
                                      "prereg/fill_prereg.py" % (key, val[:16], hm[key], cur))
                    else:
                        n_hash += 1
            notes.append("instance of %s (%d placeholders, %d file hashes current)"
                         % (template_rel, len(values), n_hash))
    n_tab = n_inl = 0
    for no, line in enumerate(text.splitlines(), 1):
        m = _TABLE_ROW.match(line)
        hits = [(m.group(1), m.group(2), "table")] if m else []
        hits += [(a, b, "inline") for a, b in _INLINE.findall(line)]
        for rel, hx, kind in hits:
            try:
                rel_n = normalize_rel(rel)
            except FreezeError as e:
                errors.append("line %d: cited path %s" % (no, e))
                continue
            p = os.path.join(root, rel_n)
            if rel.endswith("/") or os.path.isdir(p):
                continue                    # a directory named near a file's hash
            if not os.path.isfile(p):
                errors.append("line %d: cited file %s does not exist" % (no, rel_n))
                continue
            cur = sha256_file(p)
            if cur != hx:
                errors.append("line %d: %s cited with sha256 %s but it is now %s"
                              % (no, rel_n, hx[:16], cur[:16]))
            if kind == "table":
                n_tab += 1
                if rel_n not in manifest_paths:
                    errors.append("line %d: frozen-file row %s is not in the manifest" % (no, rel_n))
            else:
                n_inl += 1
    if errors:
        raise FreezeError("\n".join(errors))
    notes.insert(0, "no placeholder in %s" % filled_rel)
    notes.append("%d table-row and %d inline sha256 citations current" % (n_tab, n_inl))
    return notes


# ----------------------------------------------------------------------------------------------
# Sums
# ----------------------------------------------------------------------------------------------

def hash_all(root, paths):
    return {p: sha256_file(os.path.join(root, p)) for p in paths}


def format_sums(hashes):
    return "".join("%s  %s\n" % (hashes[p], p) for p in sorted(hashes))


def parse_sums(text):
    """FREEZE_SHA256SUMS text -> list of (sha256, path); raises FreezeError on any format issue."""
    rows, errors = [], []
    for no, line in enumerate(text.splitlines(), 1):
        m = _SUMLINE.match(line)
        if not m:
            errors.append("line %d malformed: %r" % (no, line[:80]))
            continue
        rows.append((m.group(1), m.group(2)))
    paths = [p for _, p in rows]
    if len(set(paths)) != len(paths):
        errors.append("duplicate paths")
    if paths != sorted(paths):
        errors.append("paths are not sorted")
    if text and not text.endswith("\n"):
        errors.append("missing final newline")
    if errors:
        raise FreezeError("\n".join(errors))
    return rows


def check(root, sums_rel, manifest_rel, expect=None, out=sys.stdout):
    """Return 0 if FREEZE_SHA256SUMS verifies, 1 otherwise. Never writes."""
    sums_path = os.path.join(root, sums_rel)
    if not os.path.isfile(sums_path):
        print("FAIL: %s does not exist" % sums_rel, file=out)
        return 1
    data = open(sums_path, "rb").read()
    own = sha256_bytes(data)
    bad = n_ok = 0
    try:
        rows = parse_sums(data.decode("utf-8"))
    except (FreezeError, UnicodeDecodeError) as e:
        print("FAIL: %s: %s" % (sums_rel, e), file=out)
        rows, bad = [], 1
    if not rows and not bad:
        print("FAIL: %s lists no file" % sums_rel, file=out)
        bad += 1
    for hx, p in rows:
        try:
            rel = normalize_rel(p)
        except FreezeError as e:
            print("FAIL bad path  %s (%s)" % (p, e), file=out)
            bad += 1
            continue
        full = os.path.join(root, rel)
        if not os.path.isfile(full):
            print("FAIL missing   %s" % p, file=out)
            bad += 1
        elif sha256_file(full) != hx:
            print("FAIL mismatch  %s" % p, file=out)
            bad += 1
        else:
            n_ok += 1
    nested = set(p for _, p in rows)
    mpath = os.path.join(root, manifest_rel) if manifest_rel else None
    if mpath and os.path.isfile(mpath):
        try:
            listed = set(parse_manifest(open(mpath, encoding="utf-8").read()))
            nested |= listed
            hashed = set(p for _, p in rows)
            for p in sorted(listed - hashed):
                print("FAIL listed in %s but not hashed: %s" % (manifest_rel, p), file=out)
                bad += 1
            for p in sorted(hashed - listed):
                print("FAIL hashed but not listed in %s: %s" % (manifest_rel, p), file=out)
                bad += 1
        except FreezeError as e:
            print("FAIL: %s: %s" % (manifest_rel, e), file=out)
            bad += 1
    nested_ok = []
    for p in nested:
        try:
            nested_ok.append(normalize_rel(p))
        except FreezeError:
            pass                            # already reported as a bad path
    n_errors, n_list, n_lines = verify_nested_listings(root, nested_ok)
    for e in n_errors:
        print("FAIL nested    %s" % e, file=out)
        bad += 1
    print("nested SHA256SUMS: %d listings, %d lines verified" % (n_list, n_lines), file=out)
    if expect is not None and expect.strip().lower() != own:
        print("FAIL: sha256(%s) = %s, expected %s" % (sums_rel, own, expect.strip().lower()),
              file=out)
        bad += 1
    print("%s: %d of %d files verified" % ("OK" if not bad else "FAIL", n_ok, len(rows)),
          file=out)
    print("FREEZE_SHA256SUMS sha256 %s" % own, file=out)
    return 0 if not bad else 1


def freeze(root, manifest_rel, sums_rel, filled_rel, template_rel, dry_run=False, force=False,
           out=sys.stdout, hashed_map=None):
    """Validate and write FREEZE_SHA256SUMS. Returns the exit code."""
    try:
        mpath = os.path.join(root, manifest_rel)
        if not os.path.isfile(mpath):
            raise FreezeError("manifest %s does not exist" % manifest_rel)
        paths = parse_manifest(open(mpath, encoding="utf-8").read())
        sums_n = normalize_rel(sums_rel)
        filled_rel = normalize_rel(filled_rel)
        template_rel = normalize_rel(template_rel) if template_rel else None
        listed_lower = set(p.lower() for p in paths)
        if sums_n.lower() in listed_lower:
            raise FreezeError("%s is listed in the manifest" % sums_n)
        check_listed_files(root, paths)
        print("manifest %s: %d files, all present" % (manifest_rel, len(paths)), file=out)
        for note in check_filled(root, filled_rel, template_rel, set(paths), hashed_map):
            print("prereg: " + note, file=out)
        n_errors, n_list, n_lines = verify_nested_listings(root, paths)
        if n_errors:
            raise FreezeError("\n".join(n_errors))
        print("nested SHA256SUMS: %d listings, %d lines verified" % (n_list, n_lines), file=out)
        first = hash_all(root, paths)
        second = hash_all(root, paths)
        moved = sorted(p for p in paths if first[p] != second[p])
        if moved:
            raise FreezeError("files changed while hashing: %s" % ", ".join(moved))
    except FreezeError as e:
        print("REFUSED:\n" + str(e), file=out)
        return 1
    content = format_sums(first).encode("utf-8")
    own = sha256_bytes(content)
    sums_path = os.path.join(root, sums_n)
    if dry_run:
        out.write(content.decode("utf-8"))
        print("dry run: nothing written", file=out)
        print("FREEZE_SHA256SUMS sha256 %s" % own, file=out)
        return 0
    if os.path.exists(sums_path):
        old = open(sums_path, "rb").read()
        if old == content:
            print("%s already holds this freeze; unchanged" % sums_n, file=out)
            print("FREEZE_SHA256SUMS sha256 %s" % own, file=out)
            return 0
        if not force:
            print("REFUSED:\n%s exists with different content (sha256 %s); a posted freeze is "
                  "never overwritten silently. Rename it, or pass --force for an unposted draft."
                  % (sums_n, sha256_bytes(old)), file=out)
            return 1
    tmp = sums_path + ".tmp.%d" % os.getpid()
    tmp_rel = os.path.relpath(tmp, root).replace(os.sep, "/")
    if tmp_rel.lower() in listed_lower:
        print("REFUSED:\ntemporary path %s is a listed file" % tmp_rel, file=out)
        return 1
    with open(tmp, "wb") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, sums_path)
    print("wrote %s (%d files)" % (sums_n, len(first)), file=out)
    print("FREEZE_SHA256SUMS sha256 %s" % sha256_file(sums_path), file=out)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=ROOT_DEFAULT, help="routeprog/ directory (default: parent of prereg/)")
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--sums", default=SUMS)
    ap.add_argument("--filled", default=FILLED)
    ap.add_argument("--template", default=TEMPLATE)
    ap.add_argument("--dry-run", action="store_true", help="validate and print; write nothing")
    ap.add_argument("--force", action="store_true",
                    help="replace an existing, different FREEZE_SHA256SUMS (unposted drafts only)")
    ap.add_argument("--check", action="store_true", help="verify an existing FREEZE_SHA256SUMS")
    ap.add_argument("--expect", default=None,
                    help="with --check: the publicly posted sha256 of FREEZE_SHA256SUMS")
    a = ap.parse_args(argv)
    root = os.path.abspath(a.root)
    if a.check:
        return check(root, a.sums, a.manifest, a.expect)
    if a.expect is not None:
        ap.error("--expect requires --check")
    return freeze(root, a.manifest, a.sums, a.filled, a.template, a.dry_run, a.force)


if __name__ == "__main__":
    sys.exit(main())
