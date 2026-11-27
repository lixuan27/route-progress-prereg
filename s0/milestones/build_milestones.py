#!/usr/bin/env python3
"""Build the GSM8K test-set milestone file under the frozen certificate (rp-cert-1.1).

Run from anywhere (standard library only, a few seconds of CPU):
    /usr/bin/python3 -I s0/milestones/build_milestones.py

Inputs (read only):
    s0/prompts/gsm8k_test_prompts.jsonl   fields id, index, question, gold, reference, prefix
    s0/data/gsm8k_delphi.jsonl            P3's 256 development problems (problem_id 0..255)
    src/rp_cert.py                        build_problem (never modified here)

Outputs (in this directory; a rerun is byte-identical):
    gsm8k_test_milestones.jsonl  one row per test problem:
        id, index, gold, k, vstar, v, v_rounded, q_numbers, x_numbers
        values are exact: an integer as a JSON integer, any other rational as the string 'p/q';
        v = all reference milestones V(x) in order of appearance, vstar = V* = V minus (Q u X),
        k = |V*|, q_numbers = |Q(x)|, x_numbers = |X(x)| (distinct values),
        v_rounded = [[value, decimals], ...] for the milestones the reference itself rounded
        (milestone_hit then accepts any planned value that rounds to them).
    counts.json                  row counts, k = 0 / k > 0, split at P3's 256 problems
    SHA256SUMS                   sha256 of the two outputs and this script
                                 (the inputs' sha256 are recorded in counts.json)
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))
import rp_cert as C  # noqa: E402

PROMPTS = os.path.join(ROOT, "s0", "prompts", "gsm8k_test_prompts.jsonl")
P3 = os.path.join(ROOT, "s0", "data", "gsm8k_delphi.jsonl")
OUT = os.path.join(HERE, "gsm8k_test_milestones.jsonl")
COUNTS = os.path.join(HERE, "counts.json")
SUMS = os.path.join(HERE, "SHA256SUMS")
N_P3 = 256
EXPECT = {"rows": 1319, "k0": 179, "kpos": 1140}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def exact(fr):
    """Fraction -> JSON int when integral, else the string 'p/q' (sign on the numerator)."""
    return int(fr.numerator) if fr.denominator == 1 else "%d/%d" % (fr.numerator, fr.denominator)


def write_atomic(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)


def main():
    if C.CERT_VERSION != "rp-cert-1.1":
        print("certificate version is %s, expected rp-cert-1.1" % C.CERT_VERSION)
        return 1
    with open(PROMPTS, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    with open(P3, encoding="utf-8") as f:
        p3 = [json.loads(line) for line in f if line.strip()]

    # P3's 256 development problems are GSM8K test indices 0..255 (same question text).
    p3_same = sum(1 for i, r in enumerate(p3)
                  if str(r["problem_id"]) == str(i) and i < len(rows)
                  and rows[i]["index"] == i and rows[i]["question"] == r["question"])
    if len(p3) != N_P3 or p3_same != N_P3:
        print("P3 problems are not GSM8K test indices 0..255 (%d of %d match)" % (p3_same, len(p3)))
        return 1

    out_lines = []
    n = {"k0": 0, "kpos": 0, "k0_p3": 0, "kpos_p3": 0, "k0_outside_p3": 0,
         "kpos_outside_p3": 0, "rounded_milestones": 0}
    k_hist = {}
    for i, r in enumerate(rows):
        if r["index"] != i:
            print("row %d has index %r" % (i, r["index"]))
            return 1
        prob = C.build_problem({"problem_id": r["id"], "question": r["question"],
                                "answer": r["gold"]},
                               solution=r["reference"], exemplar_prefix=r["prefix"])
        rec = {
            "id": r["id"],
            "index": r["index"],
            "gold": r["gold"],
            "k": prob.k,
            "vstar": [exact(m.v) for m in prob.vstar],
            "v": [exact(m.v) for m in prob.V],
            "v_rounded": [[exact(m.v), m.dec] for m in prob.V if m.rounded],
            "q_numbers": len(prob.Q),
            "x_numbers": len(prob.X),
        }
        out_lines.append(json.dumps(rec, ensure_ascii=True) + "\n")
        side = "p3" if r["index"] < N_P3 else "outside_p3"
        tag = "k0" if prob.k == 0 else "kpos"
        n[tag] += 1
        n["%s_%s" % (tag, side)] += 1
        n["rounded_milestones"] += len(rec["v_rounded"])
        k_hist[prob.k] = k_hist.get(prob.k, 0) + 1

    write_atomic(OUT, "".join(out_lines))
    counts = {
        "cert_version": C.CERT_VERSION,
        "rows": len(rows),
        "k0": n["k0"],
        "kpos": n["kpos"],
        "p3_development_indices": "0..255",
        "p3_question_text_match": p3_same,
        "k0_index_lt_256": n["k0_p3"],
        "kpos_index_lt_256": n["kpos_p3"],
        "k0_index_ge_256": n["k0_outside_p3"],
        "kpos_index_ge_256": n["kpos_outside_p3"],
        "rounded_milestones": n["rounded_milestones"],
        "k_histogram": {str(k): k_hist[k] for k in sorted(k_hist)},
        "inputs_sha256": {
            "s0/prompts/gsm8k_test_prompts.jsonl": sha256(PROMPTS),
            "s0/data/gsm8k_delphi.jsonl": sha256(P3),
            "src/rp_cert.py": sha256(os.path.join(ROOT, "src", "rp_cert.py")),
        },
    }
    write_atomic(COUNTS, json.dumps(counts, indent=1, sort_keys=True) + "\n")
    sums = [(sha256(OUT), os.path.basename(OUT)),
            (sha256(COUNTS), os.path.basename(COUNTS)),
            (sha256(os.path.abspath(__file__)), os.path.basename(__file__))]
    write_atomic(SUMS, "".join("%s  %s\n" % (h, p) for h, p in sorted(sums, key=lambda t: t[1])))

    bad = [key for key, val in EXPECT.items() if counts[key] != val]
    print(json.dumps({key: counts[key] for key in ("rows", "k0", "kpos", "kpos_index_ge_256",
                                                   "kpos_index_lt_256", "rounded_milestones")}))
    if bad:
        print("UNEXPECTED counts:", ", ".join("%s=%d (expected %d)" % (b, counts[b], EXPECT[b])
                                               for b in bad))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
