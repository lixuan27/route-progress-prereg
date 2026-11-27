#!/usr/bin/env python3
"""Exclusion list of the audit-v2 gate set: every G32 / O16 sample that an S0 agent displayed or
could have read during certificate development, with its provenance.

Classes (each entry carries the classes that apply to it):
  A  displayed with text and identifiers: `s0/cert-review/sample_r1.txt` (the stratified reading
     sample of the certificate review; header lines `===== <pid> i<index> ...` under a
     `######## <text file>` line).                                         -> sample level
  B  listed by identifier in the certificate-comparison outputs `changed_r1.jsonl` and
     `changed_r3.jsonl` (every sample whose certificate differs between v1.0 and the candidate;
     no text in the file, but the developers looked samples up from these lists). The files give
     only the base name of the text file; the directory (O_b, G32, O16) is recovered from the
     writing order of `cluster/rp_review_compare.py` (directories in the order ob_texts,
     g32_texts, o16_texts; files sorted inside each) and checked against the population index.
                                                                           -> sample level
  C  cases that `prereg/cert_spec.md` (sections 12, 14, 16) quotes with a problem or a tier but
     without a sample index.                                               -> cell / problem level
  D  sample text quoted in `prereg/cert_spec.md` without any identifier, located by a verbatim
     search (whitespace removed) over the whole population on the cluster
     (`cluster/rp_auditv2_pool.py`, `snippet_matches.json`). A snippet that matches at most
     D_CELL_MAX (set, checkpoint, problem) cells excludes those whole cells; a snippet that
     matches more cells is generic arithmetic and excludes the matching samples only.
                                                                           -> cell or sample level
  T  exact-text duplicates: a population sample whose shown text (cut as a labeller sees it) is
     identical to that of an O_b sample of the same problem (all 12 tiers; O_b is the development
     set) or of a class-A sample of the same problem.                      -> sample level

Output: exclusions.json  {"_meta": {...}, "problems": [...], "cells": [...], "samples": [...]}.
  sample entry: [set, tier, seed, pid, i, "classes"]; cell entry: [set, tier, seed, pid, reason];
  problem entry: [pid, reason].
Inputs in s0/audit_v2/pool/ (copied from the cluster, hashes in the output): index.csv.gz and
snippet_matches.json (cluster/rp_auditv2_pool.py), changed_r1.jsonl, changed_r3.jsonl.
Run from routeprog/: /usr/bin/python3 -I s0/audit_v2/build_exclusions.py [--out DIR]
Standard library only; imports routeprog/src/rp_cert.py (for the O_b text cut).
"""
import collections
import csv
import gzip
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
import rp_cert as c  # noqa: E402

POOL = os.path.join(HERE, "pool")
D_CELL_MAX = 40
FN = re.compile(r"delphi-(\d+e\d+)-[0-9.]+[MB]params-[0-9.]+Btokens(?:-seed(\d+))?\.jsonl$")
SETS = {"g32_texts": "G32", "o16_texts": "O16", "ob_texts": "O_b"}
POP_TIERS = ("6e20", "1e21", "1e22", "1e23")

# class C: cases quoted in cert_spec.md with a problem (and sometimes a tier) but no sample index
C_PROBLEMS = [
    ("165", "cert_spec 14 #21: the euro problem, 'on every sample of that problem'"),
    ("207", "cert_spec 14 #22: unit letter 'g', sample `40g * 2 = 80g` of problem 207, tier not stated"),
]
C_TIER_PROBLEMS = [
    ("1e23", "145", "cert_spec 14 #19: `1000/3 = 333.33`, `333.33 x 12 = 4000` (1e23, problem 145)"),
]


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def shown(text):
    """The sample as a labeller sees it (same cut as s0/audit/build_audit.py::sample_cut)."""
    y = c.cut_sample(text)
    m = c._STRICT.search(y)
    if m is not None:
        e = y.find("\n", m.end())
        y = y if e < 0 else y[:e]
    return y.strip()


def h20(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:20]


def file_ident(name):
    m = FN.search(name)
    if not m:
        raise ValueError("unrecognised text file name %r" % name)
    return m.group(1), (m.group(2) or "orig")


def load_index(path):
    """(set, tier, seed, pid, i) -> row of the population index (k > 0 samples only)."""
    idx = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            idx[(r["set"], r["tier"], r["seed"], r["pid"], int(r["i"]))] = r
    return idx


def parse_sample_dump(path):
    """Class A: identifiers of the samples displayed in a rp_review_sample.py dump."""
    out, cur = [], None
    head = re.compile(r"^===== (\d+) i(\d+) ")
    for line in open(path, encoding="utf-8"):
        if line.startswith("######## "):
            p = line.split(None, 1)[1].strip()
            setname = SETS[os.path.basename(os.path.dirname(p))]
            tier, seed = file_ident(os.path.basename(p))
            cur = (setname, tier, seed)
            continue
        m = head.match(line)
        if m:
            if cur is None:
                raise ValueError("sample header before a file header")
            out.append(cur + (m.group(1), int(m.group(2))))
    return out


def parse_changed(path):
    """Class B: identifiers in a rp_review_compare.py output. The directory is the number of
    times the (sorted) file sequence has restarted: 0 = ob_texts, 1 = g32_texts, 2 = o16_texts."""
    order = ("O_b", "G32", "O16")
    out, d, prev = [], 0, None
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        f = r["file"]
        if prev is not None and f < prev:
            d += 1
        prev = f
        if d >= len(order):
            raise ValueError("more than three directory blocks in %s" % path)
        tier, seed = file_ident(f)
        out.append((order[d], tier, seed, str(r["pid"]), int(r["i"])))
    return out


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=HERE, help="directory for exclusions.json")
    out_dir = ap.parse_args(argv).out
    idx = load_index(os.path.join(POOL, "index.csv.gz"))
    cells = collections.defaultdict(list)
    for k in idx:
        cells[k[:4]].append(k)
    src = {}

    reasons = collections.defaultdict(set)           # sample key -> classes
    cell_reasons = collections.OrderedDict()         # (set, tier, seed, pid) -> reason
    prob_reasons = collections.OrderedDict((p, r) for p, r in C_PROBLEMS)
    stats = collections.OrderedDict()

    # ---- A
    pa = os.path.join(ROOT, "s0", "cert-review", "sample_r1.txt")
    src["s0/cert-review/sample_r1.txt"] = sha256_file(pa)
    a_ids = parse_sample_dump(pa)
    missing = [k for k in a_ids if k not in idx]
    if missing:
        sys.exit("class A identifiers not in the population index: %s" % missing[:5])
    for k in a_ids:
        reasons[k].add("A")
    stats["A_displayed_sample_r1"] = len(set(a_ids))

    # ---- B
    b_all = set()
    for name in ("changed_r1.jsonl", "changed_r3.jsonl"):
        p = os.path.join(POOL, name)
        src["cluster results/s0/cert-review/" + name] = sha256_file(p)
        ids = parse_changed(p)
        pop = [k for k in ids if k[0] != "O_b"]
        bad = [k for k in pop if k[1] in POP_TIERS and k not in idx]
        if bad:
            sys.exit("class B identifiers of %s not in the population index: %s" % (name, bad[:5]))
        if any(k[0] == "O_b" and k[4] > 511 for k in ids):
            sys.exit("an O_b identifier of %s has a sample index above 511" % name)
        stats["B_%s_total" % name] = len(ids)
        stats["B_%s_population" % name] = len(pop)
        b_all.update(k for k in pop if k in idx)
    for k in b_all:
        reasons[k].add("B")
    stats["B_union_population"] = len(b_all)

    # ---- C
    for tier, pid, why in C_TIER_PROBLEMS:
        for cell in sorted(cells):
            if cell[1] == tier and cell[3] == pid:
                cell_reasons[cell] = "C: " + why
    src["prereg/cert_spec.md"] = sha256_file(os.path.join(ROOT, "prereg", "cert_spec.md"))

    # ---- D
    pm = os.path.join(POOL, "snippet_matches.json")
    src["cluster results/s0/audit_v2/snippet_matches.json"] = sha256_file(pm)
    sm = json.load(open(pm, encoding="utf-8"))
    by_snip = collections.defaultdict(list)
    for j, setname, tier, seed, pid, i in sm["matches"]:
        by_snip[j].append((setname, tier, seed, str(pid), int(i)))
    d_report = []
    for j, s in enumerate(sm["snippets"]):
        ms = by_snip.get(j, [])
        mc = sorted(set(k[:4] for k in ms))
        mode = "none" if not ms else ("cell" if len(mc) <= D_CELL_MAX else "sample")
        d_report.append({"snippet": s["text"], "source": s["source"], "n_samples": len(ms),
                         "n_cells": len(mc), "mode": mode})
        if mode == "cell":
            for cell in mc:
                cell_reasons.setdefault(cell, "D: quoted text `%s` (%s)" % (s["text"], s["source"]))
        elif mode == "sample":
            for k in ms:
                reasons[k].add("D")
    stats["D_snippets"] = len(sm["snippets"])

    # ---- T: exact-text duplicates of O_b samples and of class-A samples
    dup_keys = set()
    ob_dir = os.path.join(ROOT, "s0", "cert", "ob_texts")
    n_ob = 0
    ob_hash = hashlib.sha256()
    for f in sorted(os.listdir(ob_dir)):
        if not f.endswith(".jsonl"):
            continue
        fh = sha256_file(os.path.join(ob_dir, f))
        ob_hash.update((f + ":" + fh + "\n").encode())
        for line in open(os.path.join(ob_dir, f), encoding="utf-8"):
            r = json.loads(line)
            dup_keys.add((str(r["pid"]), h20(shown(r["text"]))))
            n_ob += 1
    src["s0/cert/ob_texts (12 files, sha256 of the name:sha256 listing)"] = ob_hash.hexdigest()
    stats["T_ob_samples_hashed"] = n_ob
    for k in a_ids:
        dup_keys.add((k[3], idx[k]["h"]))
    n_t = 0
    for k, r in idx.items():
        if (k[3], r["h"]) in dup_keys:
            reasons[k].add("T")
            n_t += 1
    stats["T_text_duplicates"] = n_t

    # ---- totals
    excluded = set(reasons)
    for cell in cell_reasons:
        excluded.update(cells[cell])
    for pid in prob_reasons:
        excluded.update(k for k in idx if k[3] == pid)
    stats["samples_listed"] = len(reasons)
    stats["cells_listed"] = len(cell_reasons)
    stats["problems_listed"] = len(prob_reasons)
    stats["population_samples"] = len(idx)
    stats["population_samples_excluded"] = len(excluded)

    def elig(kind):
        floor = ("6e20", "1e21")
        if kind == "correct_floor":
            return [k for k, r in idx.items() if r["E"] == "1" and k[1] in floor]
        if kind == "correct_large":
            return [k for k, r in idx.items() if r["E"] == "1" and k[1] not in floor]
        return [k for k, r in idx.items() if r["E"] == "0" and int(r["hits"]) >= 1 and k[1] in floor]

    eff = collections.OrderedDict()
    for kind in ("correct_floor", "correct_large", "hits_floor"):
        e = elig(kind)
        ex = [k for k in e if k in excluded]
        by_class = collections.Counter()
        for k in ex:
            cl = set(reasons.get(k, ()))
            if k[:4] in cell_reasons:
                cl.add(cell_reasons[k[:4]][0])
            if k[3] in prob_reasons:
                cl.add("C")
            for x in cl:
                by_class[x] += 1
        ch_all = collections.Counter(idx[k]["channel"] for k in e)
        ch_ex = collections.Counter(idx[k]["channel"] for k in ex)
        eff[kind] = {"eligible": len(e), "excluded": len(ex), "remaining": len(e) - len(ex),
                     "excluded_by_class": dict(sorted(by_class.items())),
                     "channel_eligible": dict(sorted(ch_all.items())),
                     "channel_excluded": dict(sorted(ch_ex.items())),
                     "problems_remaining": len(set(k[3] for k in e if k not in excluded))}
    order = {"G32": 0, "O16": 1}
    tord = {t: n for n, t in enumerate(POP_TIERS)}
    sord = {"orig": 0, "42": 1, "62746": 2}
    skey = lambda k: (order[k[0]], tord[k[1]], sord[k[2]], int(k[3]), k[4] if len(k) > 4 else 0)
    out = {
        "_meta": {
            "built_by": os.path.basename(__file__),
            "build_script_sha256": sha256_file(os.path.abspath(__file__)),
            "index_sha256": sha256_file(os.path.join(POOL, "index.csv.gz")),
            "sources": src,
            "classes": {
                "A": "displayed with text in s0/cert-review/sample_r1.txt (sample level)",
                "B": "listed in changed_r1.jsonl or changed_r3.jsonl (certificate changed between "
                     "v1.0 and a candidate; sample level)",
                "C": "quoted in cert_spec.md with a problem or tier, no sample index (cell or "
                     "problem level)",
                "D": "text quoted in cert_spec.md without identifier, located by verbatim search "
                     "(cell level if <= %d cells match, else sample level)" % D_CELL_MAX,
                "T": "shown text identical to an O_b sample or a class-A sample of the same problem",
            },
            "d_cell_max": D_CELL_MAX,
            "counts": stats,
            "effect_on_eligible": eff,
            "snippet_search": d_report,
            "not_mappable": [
                "cert_spec 14: 'about 300 equation-like lines that yielded no step' were read "
                "without a saved listing; they cannot be mapped to samples",
                "cert_spec 14 #24: synthetic inputs, not samples",
                "samples displayed only in an agent's terminal and saved nowhere cannot be listed; "
                "classes B and D are the proxy for them",
            ],
        },
        "problems": [[p, "C: " + r] for p, r in prob_reasons.items()],
        "cells": [list(cell) + [why] for cell, why in sorted(cell_reasons.items(),
                                                             key=lambda x: skey(x[0]))],
        "samples": [list(k) + ["".join(sorted(reasons[k]))] for k in sorted(reasons, key=skey)],
    }
    dst = os.path.join(out_dir, "exclusions.json")
    with open(dst + ".tmp", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=0, sort_keys=False)
    os.replace(dst + ".tmp", dst)
    print(json.dumps(stats, indent=1))
    print(json.dumps(eff, indent=1))
    for d in d_report:
        print("%-5s cells %4d samples %5d  %s" % (d["mode"], d["n_cells"], d["n_samples"], d["snippet"]))
    print("sha256", sha256_file(dst))


def load_excluded(path, index_keys):
    """The set of excluded sample keys (set, tier, seed, pid, i) among index_keys."""
    ex = json.load(open(path, encoding="utf-8"))
    probs = set(p for p, _ in ex["problems"])
    cells = set(tuple(x[:4]) for x in ex["cells"])
    samples = set((x[0], x[1], x[2], x[3], int(x[4])) for x in ex["samples"])
    return set(k for k in index_keys if k in samples or k[:4] in cells or k[3] in probs)


if __name__ == "__main__":
    main()
