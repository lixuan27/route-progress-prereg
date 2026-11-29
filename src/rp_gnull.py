#!/usr/bin/env python3
"""rp_gnull.py -- the G_null assignment (PREREG v1.0 section 4.3; g0_analysis_spec 2.1) and the
scoring of samples against foreign milestone sets. Standard library only; rp_cert is imported
read-only.

G_null of a unit = mean over its samples of [mean of 5 g values], each g being the unit's own sample
certified against the V* of a foreign unit: only the milestone set (and k) of the unit's Problem is
replaced; Q, X, D0, the gold answer and the unit letters stay the unit's own.

Assignment rule (version rp-gnull-1.0), fixed before the first readout
    Units: every GSM8K test problem with k > 0 (1,140) and every instance of the template set with
    k > 0 (4,702), k under rp-cert-1.1 with the main-protocol prefixes.
    Generator of unit u:  random.Random(S(u)),
        S(u) = int.from_bytes(sha256(("gnull:20261127:" + unit_id).encode("ascii")).digest()[:8], "big")
    (the registered seed 20261127 and the unit id; an integer seed, so the stream does not depend
    on Python's string-seeding rule).
    GSM8K test problem u: candidates = the other k > 0 test problems in index order;
        order = rng.sample(candidates, len(candidates)); the draws are taken in that order.
    Instance u of template t: candidates = the other templates with >= 1 instance of k > 0, in
        ascending template id; order = rng.sample(candidates, len(candidates)); when a template
        comes up, one of its k > 0 instances (ascending instance number) is drawn with
        rng.randrange(n). The 5 foreign units of an instance therefore come from 5 distinct other
        templates.
    For each draw f: F = [m in V*(f) : m.v not in Q(u) | X(u) and |m.v| not in Q(u) | X(u)]
        (the membership test rp_cert.build_problem uses for V*). If F is empty the draw is skipped
        and the next draw is taken ("a foreign set left empty is replaced by the next draw").
        The first 5 draws with a non-empty F are the unit's foreign sets, in draw order.
    Foreign milestones that coincide with the unit's own V* are kept (the preregistration drops
    only those inside the unit's own Q | X); their number is recorded per foreign set
    (`own_vstar_overlap`) for the report.

Files (s0/gnull/): gnull_gsm8k_test.json, gnull_symbolic.json, SHA256SUMS. Each file:
    {"header": {...rule, inputs' sha256, counts...},
     "units": {unit_id: {"foreign": [{"id", "vstar": [[value, decimals, rounded], ...],
                                      "dropped", "own_vstar_overlap"}, x5],
                         "skipped": [ids of draws whose set was left empty]}}}
    value is the exact rational as "p" or "p/q".

CLI
    python3 -I rp_gnull.py build  --prompts-dir s0/prompts --milestones s0/symbolic/gsm_symbolic_milestones.jsonl
                                  --gsm8k-milestones s0/milestones/gsm8k_test_milestones.jsonl --out-dir s0/gnull
    python3 -I rp_gnull.py verify (same arguments): regenerates and compares byte for byte
    python3 -I rp_gnull.py sums   (same arguments): writes <out-dir>/SHA256SUMS (assignment files
                                  and the code files of the readout package)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rp_cert as C          # noqa: E402  (frozen, read-only)
import rp_readout as R       # noqa: E402

GNULL_VERSION = "rp-gnull-1.0"
GNULL_SEED = 20261127
N_FOREIGN = 5
FILES = {"gsm8k_test": "gnull_gsm8k_test.json", "sym_instances": "gnull_symbolic.json"}
EXPECT_UNITS = {"gsm8k_test": 1140, "sym_instances": 4702}
RULE_TEXT = [
    "units: GSM8K test problems with k > 0; template-set instances with k > 0 (rp-cert-1.1, "
    "main-protocol prefixes)",
    "rng(u) = random.Random(int.from_bytes(sha256(('gnull:20261127:' + unit_id).encode('ascii'))"
    ".digest()[:8], 'big'))",
    "gsm8k_test: candidates = other k > 0 problems in index order; order = rng.sample(candidates, "
    "len(candidates))",
    "sym_instances: candidates = other templates with a k > 0 instance, ascending id; order = "
    "rng.sample(candidates, len(candidates)); per template taken, instance = its k > 0 instances "
    "(ascending)[rng.randrange(n)]",
    "per draw f: F = [m in V*(f) if m.v not in Q(u)|X(u) and abs(m.v) not in Q(u)|X(u)]; empty F: "
    "skip to the next draw; the first 5 non-empty F are the foreign sets",
    "foreign milestones equal to one of the unit's own V* are kept and counted (own_vstar_overlap)",
    "G_null(sample) = mean over the 5 sets of rp_cert.certify(text, problem with vstar = F, "
    "k = len(F)).g",
]


def unit_seed(unit_id: str) -> int:
    return int.from_bytes(hashlib.sha256(("gnull:%d:%s" % (GNULL_SEED, unit_id))
                                         .encode("ascii")).digest()[:8], "big")


def exact(fr: Fraction) -> str:
    return str(fr.numerator) if fr.denominator == 1 else "%d/%d" % (fr.numerator, fr.denominator)


# ----------------------------------------------------------------------------------------------
# Problems (shared with rp_aggregate_g0.py)
# ----------------------------------------------------------------------------------------------

def build_problems(set_name: str, prompts_dir: str, milestones_path: Optional[str] = None,
                   gsm8k_milestones_path: Optional[str] = None, verify_sha: bool = True
                   ) -> Tuple[List[dict], Dict[str, "C.Problem"]]:
    """(rows, {unit_id: rp_cert.Problem}) of a prompt set, built exactly as the frozen milestone
    files were (s0/milestones/build_milestones.py; src/rp_symbolic.py for instances). k is checked
    against those files when they are given."""
    rows = R.load_units(set_name, prompts_dir, verify_sha=verify_sha)
    probs: Dict[str, C.Problem] = {}
    if set_name in ("gsm8k_test", "p3", "sym_originals"):
        for r in rows:
            probs[r["id"]] = C.build_problem(
                {"problem_id": r["id"], "question": r["question"], "answer": r["gold"]},
                solution=r["reference"], exemplar_prefix=r["prefix"])
        if gsm8k_milestones_path and set_name != "sym_originals":
            ms = {m["id"]: m for m in R.read_jsonl(gsm8k_milestones_path)}
            for r in rows:
                if probs[r["id"]].k != ms[r["id"]]["k"]:
                    raise R.ProtocolError("%s: k differs from the frozen milestone file" % r["id"])
    elif set_name == "sym_instances":
        if not milestones_path:
            raise ValueError("sym_instances needs the GSM-Symbolic milestone file")
        ms = {m["id"]: m for m in R.read_jsonl(milestones_path)}
        for r in rows:
            m = ms[r["id"]]
            probs[r["id"]] = C.build_problem(
                {"problem_id": r["id"], "question": r["question"], "answer": r["gold"]},
                solution=m["reference_annotated"], exemplar_prefix=r["prefix"])
            if probs[r["id"]].k != m["k_cert"]:
                raise R.ProtocolError("%s: k differs from the frozen milestone file" % r["id"])
            if m["gold"] != r["gold"] and float(m["gold"]) != float(r["gold"].replace(",", "")):
                raise R.ProtocolError("%s: gold differs between files" % r["id"])
    else:
        raise ValueError("unknown set %r" % (set_name,))
    return rows, probs


def foreign_set(own: "C.Problem", foreign: "C.Problem") -> Tuple[list, int, int]:
    """(kept milestones, number dropped, number equal to one of own's V*)."""
    ctx = own.Q | own.X
    kept = [m for m in foreign.vstar if m.v not in ctx and abs(m.v) not in ctx]
    own_v = {m.v for m in own.vstar}
    return kept, len(foreign.vstar) - len(kept), sum(1 for m in kept if m.v in own_v)


def _entry(fid: str, kept, dropped: int, overlap: int) -> dict:
    return {"id": fid, "vstar": [[exact(m.v), int(m.dec), bool(m.rounded)] for m in kept],
            "dropped": dropped, "own_vstar_overlap": overlap}


def assign_gsm8k(rows: Sequence[dict], probs: Dict[str, "C.Problem"]) -> Dict[str, dict]:
    units = [r["id"] for r in rows if probs[r["id"]].k > 0]
    out = {}
    for u in units:
        rng = random.Random(unit_seed(u))
        cands = [v for v in units if v != u]
        order = rng.sample(cands, len(cands))
        foreign, skipped = [], []
        for f in order:
            kept, dropped, overlap = foreign_set(probs[u], probs[f])
            if not kept:
                skipped.append(f)
                continue
            foreign.append(_entry(f, kept, dropped, overlap))
            if len(foreign) == N_FOREIGN:
                break
        if len(foreign) != N_FOREIGN:
            raise R.ProtocolError("%s: fewer than %d usable foreign sets" % (u, N_FOREIGN))
        out[u] = {"foreign": foreign, "skipped": skipped}
    return out


def assign_symbolic(rows: Sequence[dict], probs: Dict[str, "C.Problem"]) -> Dict[str, dict]:
    by_t: Dict[int, List[str]] = {}
    for r in sorted(rows, key=lambda r: (r["template_id"], r["instance"])):
        if probs[r["id"]].k > 0:
            by_t.setdefault(int(r["template_id"]), []).append(r["id"])
    out = {}
    for r in rows:
        u = r["id"]
        if probs[u].k == 0:
            continue
        rng = random.Random(unit_seed(u))
        cands = [t for t in sorted(by_t) if t != int(r["template_id"])]
        order = rng.sample(cands, len(cands))
        foreign, skipped = [], []
        for t in order:
            f = by_t[t][rng.randrange(len(by_t[t]))]
            kept, dropped, overlap = foreign_set(probs[u], probs[f])
            if not kept:
                skipped.append(f)
                continue
            foreign.append(_entry(f, kept, dropped, overlap))
            if len(foreign) == N_FOREIGN:
                break
        if len(foreign) != N_FOREIGN:
            raise R.ProtocolError("%s: fewer than %d usable foreign sets" % (u, N_FOREIGN))
        out[u] = {"foreign": foreign, "skipped": skipped}
    return out


def render(set_name: str, units: Dict[str, dict], inputs_sha256: Dict[str, str]) -> str:
    n_f = sum(len(v["foreign"]) for v in units.values())
    header = {
        "gnull_version": GNULL_VERSION, "set": set_name, "seed": GNULL_SEED,
        "n_foreign": N_FOREIGN, "cert_version": C.CERT_VERSION, "rule": RULE_TEXT,
        "inputs_sha256": inputs_sha256, "n_units": len(units),
        "counts": {
            "foreign_sets": n_f,
            "units_with_skipped_draw": sum(1 for v in units.values() if v["skipped"]),
            "skipped_draws": sum(len(v["skipped"]) for v in units.values()),
            "foreign_sets_with_dropped_milestone":
                sum(1 for v in units.values() for f in v["foreign"] if f["dropped"]),
            "foreign_sets_with_own_vstar_overlap":
                sum(1 for v in units.values() for f in v["foreign"] if f["own_vstar_overlap"]),
            "foreign_milestones": sum(len(f["vstar"]) for v in units.values()
                                      for f in v["foreign"]),
        }}
    lines = ['{"header": %s,' % json.dumps(header, sort_keys=True, ensure_ascii=True),
             ' "units": {']
    ids = list(units)
    for i, u in enumerate(ids):
        lines.append('  %s: %s%s' % (json.dumps(u), json.dumps(units[u], sort_keys=True,
                                                               separators=(",", ":")),
                                     "," if i + 1 < len(ids) else ""))
    lines.append(" }}")
    return "\n".join(lines) + "\n"


def build_all(prompts_dir: str, milestones: str, gsm8k_milestones: str) -> Dict[str, str]:
    """{file name: text} of the two assignment files."""
    cert_sha = R.sha256_file(os.path.abspath(C.__file__))
    out = {}
    rows, probs = build_problems("gsm8k_test", prompts_dir, None, gsm8k_milestones)
    out[FILES["gsm8k_test"]] = render("gsm8k_test", assign_gsm8k(rows, probs), {
        "s0/prompts/gsm8k_test_prompts.jsonl": R.PROMPT_FILES["gsm8k_test_prompts.jsonl"],
        "s0/milestones/gsm8k_test_milestones.jsonl": R.sha256_file(gsm8k_milestones),
        "src/rp_cert.py": cert_sha})
    rows, probs = build_problems("sym_instances", prompts_dir, milestones)
    out[FILES["sym_instances"]] = render("sym_instances", assign_symbolic(rows, probs), {
        "s0/prompts/gsm_symbolic_prompts.jsonl": R.PROMPT_FILES["gsm_symbolic_prompts.jsonl"],
        "s0/symbolic/gsm_symbolic_milestones.jsonl": R.sha256_file(milestones),
        "src/rp_cert.py": cert_sha})
    return out


# ----------------------------------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------------------------------

def load_assignment(path: str, set_name: str) -> Dict[str, dict]:
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    h = d["header"]
    if h["gnull_version"] != GNULL_VERSION or h["set"] != set_name or h["seed"] != GNULL_SEED:
        raise R.ProtocolError("%s is not the %s assignment of %s" % (path, set_name, GNULL_VERSION))
    if h["cert_version"] != C.CERT_VERSION:
        raise R.ProtocolError("%s was built under %s" % (path, h["cert_version"]))
    if len(d["units"]) != h["n_units"]:
        raise R.ProtocolError("%s: unit count differs from its header" % path)
    return d["units"]


def foreign_problems(own: "C.Problem", entry: dict) -> List["C.Problem"]:
    """The unit's Problem with its milestone set replaced by each of the 5 foreign sets."""
    out = []
    for f in entry["foreign"]:
        vs = tuple(C.Milestone(Fraction(v), int(dec), bool(rounded)) for v, dec, rounded in
                   f["vstar"])
        if not vs:
            raise R.ProtocolError("empty foreign set in the assignment")
        out.append(own._replace(vstar=vs, k=len(vs)))
    if len(out) != N_FOREIGN:
        raise R.ProtocolError("a unit has %d foreign sets" % len(out))
    return out


def g_null_sample(text: str, fprobs: Sequence["C.Problem"], implicit: bool = False) -> float:
    """Mean of the 5 planning-layer g values of one sample against the foreign sets."""
    return sum(C.certify(text, fp, implicit=implicit).g for fp in fprobs) / len(fprobs)


PACKAGE_CODE = ("src/rp_readout.py", "src/rp_nll_ms.py", "src/rp_gnull.py",
                "src/rp_aggregate_g0.py", "cluster/rp_readout_job.sh")


def write_sums(out_dir: str) -> str:
    """s0/gnull/SHA256SUMS: the two assignment files, then the code of the readout package
    (paths relative to the listing's directory, as prereg/freeze.py resolves nested listings)."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    lines = ["%s  %s\n" % (R.sha256_file(os.path.join(out_dir, n)), n)
             for n in sorted(FILES.values())]
    for rel in PACKAGE_CODE:
        full = os.path.join(root, rel)
        lines.append("%s  %s\n" % (R.sha256_file(full),
                                   os.path.relpath(full, os.path.abspath(out_dir))))
    text = "".join(lines)
    R.write_bytes_atomic(os.path.join(out_dir, "SHA256SUMS"), text.encode("ascii"))
    return text


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="G_null assignment files")
    ap.add_argument("cmd", choices=["build", "verify", "sums"])
    ap.add_argument("--prompts-dir", required=True)
    ap.add_argument("--milestones", required=True)
    ap.add_argument("--gsm8k-milestones", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "sums":
        sys.stdout.write(write_sums(args.out_dir))
        return 0
    texts = build_all(args.prompts_dir, args.milestones, args.gsm8k_milestones)
    rc = 0
    for name, text in sorted(texts.items()):
        path = os.path.join(args.out_dir, name)
        n_units = json.loads(text)["header"]["n_units"]
        set_name = [s for s, f in FILES.items() if f == name][0]
        if n_units != EXPECT_UNITS[set_name]:
            print("UNEXPECTED unit count %d in %s (expected %d)" % (n_units, name,
                                                                    EXPECT_UNITS[set_name]))
            rc = 1
        if args.cmd == "build":
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    if f.read() != text:
                        print("REFUSED: %s exists and differs (the assignment is fixed before "
                              "the first readout; never rebuilt in place)" % path)
                        return 1
                print("unchanged %s" % path)
            else:
                os.makedirs(args.out_dir, exist_ok=True)
                R.write_bytes_atomic(path, text.encode("utf-8"))
                print("wrote %s" % path)
        else:
            with open(path, encoding="utf-8") as f:
                same = f.read() == text
            print("%s %s" % ("identical" if same else "DIFFERENT", path))
            rc = rc or (0 if same else 1)
        print(json.dumps(json.loads(text)["header"]["counts"], sort_keys=True))
    return rc


if __name__ == "__main__":
    sys.exit(main())
