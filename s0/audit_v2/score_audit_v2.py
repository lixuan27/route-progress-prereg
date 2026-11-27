#!/usr/bin/env python3
"""Score the human audit v2 of route certificate rp-cert-1.1 (gate set + hit set).

The first line printed is the sha256 of the labels file.

Inputs
  labels JSON   one object keyed by item id.
                correct items: {"genuine": "是"|"否"|"不确定"|"", "same_route": "是"|"否"|"", "note": str}
                hit items:     {"hits": {value_string: "是"|"否"|"不确定"|""}, "note": str}
                An empty string means not labelled. "note" is ignored.
  key JSON      audit_v2_key.json written by build_audit_v2.py.

Correct (gate) set
  miss  = P(channel in {unsup, none} | human 是)
  false = P(channel in {ref, alt}    | human 否)
  不确定 is excluded from both rates and counted. Rates are pooled over the scored items (the 250
  gate items plus any extension batch activated by the rule below), with Wilson 95% intervals;
  the same rates are reported per stratum (floor = 6e20, 1e21; large = 1e22, 1e23).
  Decision (point estimates, pooled): pass iff miss <= 0.10 and false <= 0.05, each on a
  denominator of at least MIN_DENOM = 20.
  Extension rule (pre-specified): if fewer than 20 scored items are labelled 是, the next batch of
  25 of the large-stratum reserve is added; if fewer than 20 are labelled 否, the next batch of
  the floor-stratum reserve is added; repeated until both counts reach 20 or the needed reserve
  is exhausted. A criterion whose denominator is still below 20 after exhaustion is
  "undetermined" and counts as not passed. A batch enters only when the rule calls for it, in
  reserve order; labels of batches that the rule did not call for are ignored and counted.
  No rate is computed while a scored item is unlabelled (status "incomplete") or while a batch
  that the rule calls for is unlabelled (status "extension_pending").
  Variants: "default" is the registered certificate; "implicit" (certify(..., implicit=True),
  channels stored in the key) is scored on the same labels and items; it can replace the default
  as the frozen certificate only through the certificate-decision rule below.
  The extension rule depends on the labels only, so both variants are scored on the same items.

Hit set (gate, PREREG 4.2)
  gate hit precision = values labelled 是 / (是 + 否 + 不确定), i.e. 不确定 counted as 否
  (conservative), over all hit values pooled. The gate is "incomplete" while any hit value is
  unlabelled, "undetermined" if there is no labelled value, otherwise "passed" iff the gate
  precision is >= HIT_THRESHOLD = 0.80, else "failed". Only "passed" counts as passing.
  Also reported: precision = 是 / (是 + 否) with 不确定 excluded, a Wilson 95% interval over values
  and an item-cluster bootstrap 95% interval (items resampled with replacement, BOOT_B = 10000
  draws, random.Random(20261128), percentile method).

Certificate decision (PREREG 4.2): "default" if the default variant passes miss, false and the hit
gate; otherwise "implicit" if the default fails only the miss criterion and the implicit variant
passes miss, false and the hit gate; otherwise "fail". The hit gate does not depend on the variant.

No rate before the final label file (PREREG 4.2, "No rate is printed before the final version"):
  while ANY hit value, any required correct label or any batch the extension rule calls for is
  unlabelled, the decision is "pending" and neither the printed text nor the --json file nor the
  value returned by score() holds a miss rate, a false rate, a hit precision, an interval, a
  channel-by-label table, a criterion or a gate verdict - for either set, including the one that
  is already completely labelled. What is given then: the status of each set, the number of
  labelled 是 / 否 / 不确定 and unlabelled correct items (these counts do not involve the
  certificate), the reserve files the rule calls for, the number of labelled and unlabelled hit
  values (not their 是 / 否 split, which would be the precision), and "pending"; exit status 3.
  score(..., partial=True) returns the unsuppressed intermediate result; it exists for the unit
  tests of the arithmetic and is not used by main().

Exit status: 0 scored (final, complete label file); 2 label error; 3 pending (anything unlabelled
or an extension batch called for), no rate printed.
Usage: python3 score_audit_v2.py --labels <labels.json> [--key audit_v2_key.json] [--json out.json]
Standard library only.
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
Z95 = 1.959963984540054
CERTIFIED = frozenset(("ref", "alt"))
NOT_CERTIFIED = frozenset(("unsup", "none"))
LAB = {"是": "yes", "否": "no", "不确定": "unsure"}
ROUTE = {"是": True, "否": False}
STRATA = ("floor", "large")
GROUPS = ("pooled",) + STRATA
VARIANTS = ("default", "implicit")
THRESHOLDS = {"miss": 0.10, "false": 0.05}
HIT_THRESHOLD = 0.80
MIN_DENOM = 20
BOOT_B = 10000
BOOT_SEED = 20261128
EXTEND = {"yes": "large", "no": "floor"}     # which stratum's reserve supplies which label


class LabelError(ValueError):
    pass


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def wilson(k, n, z=Z95):
    """Wilson score interval for k successes in n trials; (None, None) if n == 0."""
    if n == 0:
        return None, None
    if not 0 <= k <= n:
        raise ValueError("k must be in [0, n]")
    p = k / n
    z2 = z * z
    den = 1.0 + z2 / n
    centre = (p + z2 / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / den
    lo = 0.0 if k == 0 else max(0.0, centre - half)    # exact endpoints at k = 0 and k = n
    hi = 1.0 if k == n else min(1.0, centre + half)
    return lo, hi


def rate(k, n):
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": (k / n) if n else None, "wilson95": [lo, hi]}


def cohen_kappa(a, b, c, d):
    """2x2 table [[a, b], [c, d]] (rows: certificate ref / alt; columns: human 是 / 否)."""
    n = a + b + c + d
    if n == 0:
        return None
    po = (a + d) / n
    pe = ((a + b) * (a + c) + (c + d) * (b + d)) / (n * n)
    if pe >= 1.0:
        return None
    return (po - pe) / (1.0 - pe)


def load_key(path):
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return raw


def _val(x, table, what, iid):
    x = "" if x is None else str(x).strip()
    if x and x not in table:
        raise LabelError("item %s: %s must be one of %s or empty, got %r" % (
            iid, what, "/".join(table), x))
    return table[x] if x else None


def normalise_labels(raw, key):
    """Validate a labels mapping against the key.
    Returns (correct, hits): correct[id] = {"genuine": yes|no|unsure|None, "same_route": bool|None};
    hits[id] = {value: yes|no|unsure|None} with exactly the item's hit values as keys."""
    if not isinstance(raw, dict):
        raise LabelError("labels must be a JSON object keyed by item id")
    kc, kh = key["correct"], key["hits"]
    correct, hits = {}, {}
    for iid, lab in raw.items():
        if iid.startswith("_"):
            continue
        if not isinstance(lab, dict):
            raise LabelError("label of %s must be an object" % iid)
        if iid in kc:
            if "hits" in lab:
                raise LabelError("item %s is a correct item but carries hit labels" % iid)
            correct[iid] = {"genuine": _val(lab.get("genuine"), LAB, "genuine", iid),
                            "same_route": _val(lab.get("same_route"), ROUTE, "same_route", iid)}
        elif iid in kh:
            h = lab.get("hits")
            if not isinstance(h, dict):
                raise LabelError("item %s is a hit item: it needs a \"hits\" object" % iid)
            want = kh[iid]["hit_values"]
            extra = [v for v in h if v not in want]
            if extra:
                raise LabelError("item %s: unknown hit value(s) %r (expected %r)" % (iid, extra, want))
            hits[iid] = {v: _val(h.get(v), LAB, "hit label", iid) for v in want}
        else:
            raise LabelError("unknown item id %r" % iid)
    return correct, hits


def channel_of(rec, variant):
    if variant == "default":
        return rec["certificate"]["channel"]
    if variant == "implicit":
        return rec["variant_implicit"]["channel"]
    raise ValueError("variant must be default or implicit")


# ------------------------------------------------------------------------------------------------
# correct (gate) set
# ------------------------------------------------------------------------------------------------

def batch_ids(key):
    """stratum -> list of id lists: index 0 = the gate items, then the extension batches in order."""
    out = {s: {} for s in STRATA}
    for iid, r in key["correct"].items():
        out[r["stratum"]].setdefault(int(r["batch"]), []).append(iid)
    res = {}
    for s in STRATA:
        bs = sorted(out[s])
        if bs != list(range(len(bs))):
            raise ValueError("stratum %s: batch numbers are not 0..n" % s)
        res[s] = [sorted(out[s][b], key=lambda i: key["correct"][i]["rank_in_stratum"]) for b in bs] or [[]]
    return res


def batch_code(key, stratum, batch):
    for code, b in key.get("extension_batches", {}).items():
        if b["stratum"] == stratum and int(b["batch"]) == batch:
            return code
    return None


def resolve_extension(key, correct):
    """Apply the extension rule. Returns a dict with the scored ids, the batches used per stratum,
    and a status: "complete" | "incomplete" | "extension_pending"."""
    batches = batch_ids(key)
    used = {s: 0 for s in STRATA}                     # number of extension batches activated
    active = [i for s in STRATA for i in batches[s][0]]
    log = []

    def missing(ids):
        return [i for i in ids if correct.get(i, {}).get("genuine") is None]

    def counts(ids):
        n = {"yes": 0, "no": 0, "unsure": 0}
        for i in ids:
            n[correct[i]["genuine"]] += 1
        return n

    miss0 = missing(active)
    if miss0:
        return {"status": "incomplete", "active": active, "used": used, "missing": miss0,
                "pending": [], "log": log, "exhausted": {s: False for s in STRATA}}
    while True:
        n = counts(active)
        call = []
        for lab, s in sorted(EXTEND.items()):
            if n[lab] < MIN_DENOM and used[s] + 1 < len(batches[s]):
                call.append((lab, s, used[s] + 1))
        if not call:
            break
        pend = []
        for lab, s, b in call:
            ids = batches[s][b]
            if missing(ids):
                pend.append({"stratum_code": batch_code(key, s, b), "n_items": len(ids),
                             "n_unlabelled": len(missing(ids))})
        if pend:
            return {"status": "extension_pending", "active": active, "used": used, "missing": [],
                    "pending": pend, "log": log, "counts": n,
                    "exhausted": {s: used[s] + 1 >= len(batches[s]) for s in STRATA}}
        for lab, s, b in call:
            active = active + batches[s][b]
            used[s] = b
            log.append({"because": "fewer than %d items labelled %s (%d)" % (
                MIN_DENOM, "是" if lab == "yes" else "否", n[lab]),
                "added_batch": batch_code(key, s, b), "n_items": len(batches[s][b])})
    exhausted = {s: used[s] + 1 >= len(batches[s]) for s in STRATA}
    ignored = [i for s in STRATA for b in range(used[s] + 1, len(batches[s])) for i in batches[s][b]
               if correct.get(i, {}).get("genuine") is not None]
    return {"status": "complete", "active": active, "used": used, "missing": [], "pending": [],
            "log": log, "exhausted": exhausted, "ignored_labelled": len(ignored)}


def score_group(key, correct, ids, variant):
    table = {}
    n_unsure = yes_n = yes_miss = no_n = no_false = 0
    for i in ids:
        ch = channel_of(key["correct"][i], variant)
        h = correct[i]["genuine"]
        table.setdefault(ch, {"yes": 0, "no": 0, "unsure": 0})[h] += 1
        if h == "unsure":
            n_unsure += 1
        elif h == "yes":
            yes_n += 1
            yes_miss += ch in NOT_CERTIFIED
        else:
            no_n += 1
            no_false += ch in CERTIFIED
    return {"n_items": len(ids), "n_unsure": n_unsure, "n_yes": yes_n, "n_no": no_n,
            "channel_by_human": table, "miss": rate(yes_miss, yes_n), "false": rate(no_false, no_n)}


def criterion(r, name):
    """passed | failed | undetermined (denominator below MIN_DENOM: counts as not passed)."""
    if r["n"] < MIN_DENOM:
        return "undetermined"
    return "passed" if r["rate"] <= THRESHOLDS[name] else "failed"


def route_agreement(key, correct, ids, variant):
    a = b = c = d = blank = 0
    for i in ids:
        ch = channel_of(key["correct"][i], variant)
        lab = correct[i]
        if ch not in CERTIFIED or lab["genuine"] != "yes":
            continue
        s = lab["same_route"]
        if s is None:
            blank += 1
        elif ch == "ref":
            a, b = a + s, b + (not s)
        else:
            c, d = c + s, d + (not s)
    out = rate(a + d, a + b + c + d)
    out.update({"ref_yes": a, "ref_no": b, "alt_yes": c, "alt_no": d,
                "kappa": cohen_kappa(a, b, c, d), "n_blank": blank})
    return out


def score_correct(key, correct):
    ext = resolve_extension(key, correct)
    res = {"status": ext["status"], "n_scored_items": len(ext["active"]),
           "extension": {"batches_used": ext["used"], "log": ext["log"],
                         "reserve_exhausted": ext["exhausted"], "pending": ext["pending"],
                         "ignored_labelled_reserve_items": ext.get("ignored_labelled", 0)},
           "n_missing": len(ext["missing"]), "variants": {}}
    lc = {"yes": 0, "no": 0, "unsure": 0}             # labels only: no certificate output involved
    for i in ext["active"]:
        g = correct.get(i, {}).get("genuine")
        if g is not None:
            lc[g] += 1
    res["label_counts"] = lc
    if ext["status"] != "complete":
        return res
    ids = ext["active"]
    for v in VARIANTS:
        groups = {}
        for g in GROUPS:
            gi = ids if g == "pooled" else [i for i in ids if key["correct"][i]["stratum"] == g]
            groups[g] = score_group(key, correct, gi, v)
            groups[g]["route_agreement"] = route_agreement(key, correct, gi, v)
        p = groups["pooled"]
        crit = {"miss": criterion(p["miss"], "miss"), "false": criterion(p["false"], "false")}
        res["variants"][v] = {"groups": groups, "criteria": crit,
                              "passed": all(x == "passed" for x in crit.values())}
    return res


# ------------------------------------------------------------------------------------------------
# hit set
# ------------------------------------------------------------------------------------------------

def bootstrap_ci(pairs, B=BOOT_B, seed=BOOT_SEED):
    """Item-cluster percentile interval of sum(yes) / sum(n) over items [(yes, n), ...]."""
    pairs = [p for p in pairs if p[1] > 0]
    m = len(pairs)
    if m == 0:
        return None, None
    rng = random.Random(seed)
    stats = []
    for _ in range(B):
        y = n = 0
        for _j in range(m):
            a, b = pairs[rng.randrange(m)]
            y += a
            n += b
        stats.append(y / n)
    stats.sort()

    def q(p):
        x = p * (B - 1)
        lo = int(math.floor(x))
        hi = min(lo + 1, B - 1)
        return stats[lo] + (stats[hi] - stats[lo]) * (x - lo)
    return q(0.025), q(0.975)


def score_hits(key, hits, B=BOOT_B):
    n_values = n_missing = n_unsure = yes = no = 0
    pairs, n_items_missing = [], 0
    for iid, rec in key["hits"].items():
        lab = hits.get(iid, {})
        y = n = 0
        miss_here = False
        for v in rec["hit_values"]:
            n_values += 1
            x = lab.get(v)
            if x is None:
                n_missing += 1
                miss_here = True
            elif x == "unsure":
                n_unsure += 1
            else:
                n += 1
                y += x == "yes"
        n_items_missing += miss_here
        yes += y
        no += n - y
        pairs.append((y, n))
    r = rate(yes, yes + no)
    g = rate(yes, yes + no + n_unsure)
    lo, hi = bootstrap_ci(pairs, B=B)
    per_item = [y / n for y, n in pairs if n]
    complete = n_missing == 0
    if not complete:
        gate = "incomplete"
    elif g["rate"] is None:
        gate = "undetermined"
    else:
        gate = "passed" if g["rate"] >= HIT_THRESHOLD else "failed"
    return {"n_items": len(key["hits"]), "n_values": n_values, "n_unlabelled_values": n_missing,
            "n_items_with_unlabelled_value": n_items_missing, "n_unsure_values": n_unsure,
            "n_yes": yes, "n_no": no, "complete": complete,
            "gate_precision": g, "gate_threshold": HIT_THRESHOLD, "gate": gate,
            "precision": r, "bootstrap95_item_cluster": [lo, hi], "bootstrap_draws": B,
            "n_items_in_bootstrap": len(per_item),
            "mean_item_precision": (sum(per_item) / len(per_item)) if per_item else None}


def certificate_decision(c, h):
    """PREREG 4.2: which certificate freezes, from the scored correct set c and hit set h."""
    if c["status"] != "complete" or not h["complete"]:
        return {"status": "pending", "certificate": None}
    hit_ok = h["gate"] == "passed"
    d, i = c["variants"]["default"], c["variants"]["implicit"]
    if d["passed"] and hit_ok:
        return {"status": "decided", "certificate": "default"}
    only_miss = d["criteria"]["miss"] != "passed" and d["criteria"]["false"] == "passed"
    if only_miss and hit_ok and i["passed"]:
        return {"status": "decided", "certificate": "implicit"}
    return {"status": "decided", "certificate": "fail"}


def suppress_pending(res):
    """The view of a pending result that may be shown: label counts and statuses, no rate.
    Applied by score() whenever the decision is not "decided"."""
    c, h = res["correct"], res["hits"]
    return {
        "correct": {"status": c["status"], "n_scored_items": c["n_scored_items"],
                    "extension": c["extension"], "n_missing": c["n_missing"],
                    "label_counts": c["label_counts"], "variants": {}, "rates": "withheld"},
        "hits": {"n_items": h["n_items"], "n_values": h["n_values"],
                 "n_labelled_values": h["n_values"] - h["n_unlabelled_values"],
                 "n_unlabelled_values": h["n_unlabelled_values"],
                 "n_items_with_unlabelled_value": h["n_items_with_unlabelled_value"],
                 "complete": h["complete"], "gate": "incomplete" if not h["complete"] else "pending",
                 "rates": "withheld"},
        "decision": {"status": "pending", "certificate": None},
    }


# ------------------------------------------------------------------------------------------------
# output
# ------------------------------------------------------------------------------------------------

def _fmt(r):
    if r["rate"] is None:
        return "%d/%d  n/a" % (r["k"], r["n"])
    lo, hi = r["wilson95"]
    return "%d/%d = %.3f  [%.3f, %.3f]" % (r["k"], r["n"], r["rate"], lo, hi)


def render_pending(res, L):
    c, h = res["correct"], res["hits"]
    e, lc = c["extension"], c["label_counts"]
    L.append("")
    L.append("CORRECT (gate) set: status %s, scored items %d" % (c["status"], c["n_scored_items"]))
    for x in e["log"]:
        L.append("  extension: %s -> batch %s (%d items)" % (x["because"], x["added_batch"], x["n_items"]))
    L.append("  labelled 是 %d, 否 %d, 不确定 %d; unlabelled %d" % (
        lc["yes"], lc["no"], lc["unsure"], c["n_missing"]))
    if e["pending"]:
        L.append("  the extension rule calls for:")
        for p in e["pending"]:
            L.append("    reserve/ext_%s.json (%d items, %d unlabelled)" % (
                p["stratum_code"], p["n_items"], p["n_unlabelled"]))
    L.append("")
    L.append("HIT set (gate): items %d, hit values %d, labelled %d, unlabelled %d: %s" % (
        h["n_items"], h["n_values"], h["n_labelled_values"], h["n_unlabelled_values"],
        "complete" if h["complete"] else "INCOMPLETE"))
    L.append("")
    L.append("pending: the label file is not final (unlabelled items or a reserve batch called for); "
             "nothing is computed or printed beyond the label counts above")
    L.append("certificate: pending")
    return "\n".join(L)


def render_text(res, meta):
    L = []
    L.append("certificate %s (sha256 %s), key seed %s" % (
        meta.get("cert_version", "?"), str(meta.get("cert_sha256", "?"))[:16], meta.get("seed", "?")))
    if res.get("decision", {}).get("status") != "decided":
        return render_pending(res, L)
    c = res["correct"]
    L.append("")
    L.append("CORRECT (gate) set: status %s, scored items %d" % (c["status"], c["n_scored_items"]))
    e = c["extension"]
    for x in e["log"]:
        L.append("  extension: %s -> batch %s (%d items)" % (x["because"], x["added_batch"], x["n_items"]))
    if e["ignored_labelled_reserve_items"]:
        L.append("  %d labelled reserve items were not called for by the rule and are ignored"
                 % e["ignored_labelled_reserve_items"])
    for v in VARIANTS:
        r = c["variants"][v]
        L.append("  variant %s%s" % (v, "  (registered certificate)" if v == "default"
                                     else "  (implicit = True; alternative, see certificate decision)"))
        for g in GROUPS:
            s = r["groups"][g]
            L.append("    [%s] items %d, 是 %d, 否 %d, 不确定 %d" % (
                g, s["n_items"], s["n_yes"], s["n_no"], s["n_unsure"]))
            L.append("      miss   P(unsup|none | 是) %s" % _fmt(s["miss"]))
            L.append("      false  P(ref|alt   | 否) %s" % _fmt(s["false"]))
            L.append("      channel x human %s" % json.dumps(s["channel_by_human"], sort_keys=True))
            a = s["route_agreement"]
            L.append("      ref/alt vs same_route: agree %s  kappa %s  blank %d" % (
                _fmt(a), "n/a" if a["kappa"] is None else "%.3f" % a["kappa"], a["n_blank"]))
        L.append("    criteria (pooled, point estimate, denominator >= %d): miss <= %.2f %s; "
                 "false <= %.2f %s" % (MIN_DENOM, THRESHOLDS["miss"], r["criteria"]["miss"],
                                       THRESHOLDS["false"], r["criteria"]["false"]))
        L.append("    DECISION %s: %s" % (v, "PASSED" if r["passed"] else "NOT PASSED"))
    h = res["hits"]
    L.append("")
    L.append("HIT set (gate): items %d, hit values %d, unlabelled %d, 不确定 %d" % (
        h["n_items"], h["n_values"], h["n_unlabelled_values"], h["n_unsure_values"]))
    L.append("  gate precision (不确定 counted as 否) %s  threshold >= %.2f: %s" % (
        _fmt(h["gate_precision"]), h["gate_threshold"], h["gate"]))
    b = h["bootstrap95_item_cluster"]
    L.append("  precision (不确定 excluded) %s   item-cluster bootstrap95 %s" % (
        _fmt(h["precision"]), "n/a" if b[0] is None else "[%.3f, %.3f]" % (b[0], b[1])))
    L.append("")
    L.append("CERTIFICATE DECISION: %s" % res["decision"]["certificate"])
    return "\n".join(L)


def score(key, raw_labels, boot_b=BOOT_B, partial=False):
    """Score a label mapping. While the decision is pending the result is reduced to label counts
    (suppress_pending); partial=True returns the intermediate result instead (unit tests only)."""
    correct, hits = normalise_labels(raw_labels, key)
    c = score_correct(key, correct)
    h = score_hits(key, hits, B=boot_b)
    res = {"correct": c, "hits": h, "decision": certificate_decision(c, h)}
    if res["decision"]["status"] != "decided" and not partial:
        res = suppress_pending(res)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--labels", required=True)
    ap.add_argument("--key", default=os.path.join(HERE, "audit_v2_key.json"))
    ap.add_argument("--json", default=None, help="also write the result as JSON here")
    a = ap.parse_args(argv)
    lab_sha = sha256_file(a.labels)
    print("labels sha256 %s  %s" % (lab_sha, os.path.basename(a.labels)))
    print("key    sha256 %s" % sha256_file(a.key))
    key = load_key(a.key)
    with open(a.labels, encoding="utf-8") as f:
        raw = json.load(f)
    try:
        res = score(key, raw)
    except LabelError as e:
        print("label error: %s" % e, file=sys.stderr)
        return 2
    meta = key.get("_meta", {})
    res["labels_sha256"] = lab_sha
    res["key_meta"] = {k: meta.get(k) for k in ("cert_version", "cert_sha256", "items_sha256", "seed")}
    print(render_text(res, meta))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
    return 0 if res["decision"]["status"] == "decided" else 3


if __name__ == "__main__":
    sys.exit(main())
