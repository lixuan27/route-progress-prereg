#!/usr/bin/env python3
"""Build the blind human-audit GATE set v2 of route certificate rp-cert-1.1.

Why v2: the v1 set (s0/audit, the 252 correct O_b samples) was read while the certificate was
developed, so it is a development set (report-only). This set is drawn from samples nobody read.

Population: the P3-protocol self-samples G32 (32 per problem, sampler seed 1) and O16 (16 per
problem, sampler seed 0) of ten checkpoints (6e20, 1e21, 1e22: orig, seed42, seed62746; 1e23 orig),
223 problems with k > 0, minus `exclusions.json` (build_exclusions.py).

Sets (the SELECTION uses one public `random.Random(SEED)` stream, SEED = 20261128, in the fixed
order below):
  correct  E = 1 (P3 strict rule). Two strata: floor = 6e20 and 1e21 (6 checkpoints),
           large = 1e22 (3 checkpoints) and 1e23. Per stratum the eligible samples are put in the
           canonical order (set G32 < O16, tier, seed orig < 42 < 62746, problem id, sample index),
           shuffled, and walked: a sample is accepted unless its problem already has
           CAP_CORRECT = 2 accepted samples in this stratum or an accepted sample of the same
           problem has the same shown text. The first N_CORRECT = 125 accepted samples are the
           gate set; the following accepted samples, in batches of BATCH = 25, are the reserve of
           the pre-specified extension rule (score_audit_v2.py).
  hits     E = 0 and >= 1 milestone hit, floor stratum only; same procedure with a cap of 1 per
           problem; the first N_HITS = 100 accepted samples.
  Public stream, in order: (1) shuffle floor-correct, (2) shuffle large-correct, (3) shuffle
  floor-hits. Nothing else is drawn from it: it fixes which samples are drawn and reserved.

Blinding stream (everything a labeller sees that could identify the stratum): a second
`random.Random(BLIND_SEED)` stream, where BLIND_SEED is a 128-bit integer from
`secrets.randbits(128)` that is stored ONLY in audit_v2_key.json (`_meta.blind_seed`) and is never
printed. In order: (1) item ids for [floor accepted, large accepted, hits], (2) shuffle the 250
gate items, (3) shuffle the 100 hit items, (4) batch codes (floor batches, then large), (5) the
item order inside each reserve batch file (batches in the order of (4)). Replaying the public
stream therefore reveals nothing about ids, batch codes or file order.
The blind seed is read from the existing key (--blind-key, default <out>/audit_v2_key.json) when
there is one, so that a rebuild is byte-identical; a new one is generated only when there is no
such key or when --new-blind-seed is given (this replaces every id and batch code).

Outputs (in --out):
  audit_v2_items.json            350 blind items (250 correct, then 100 hits), each block shuffled
  audit_v2_key.json              answer key: identifiers, certificate outputs, steps, the hit values
                                 with the step lines that produced them, the full shuffled reserve
                                 order of each stratum, the extension batches
  audit_v2_labels_template.json  empty labels for the 350 items
  page/audit_v2_page_data.json   {"items": [...], "exemplars": [...]} for the labelling page
  reserve/ext_<code>.json        one file per extension batch (same shape as the page data, plus
                                 an empty labels template); neither the code nor the item order
                                 reveals the stratum or the reserve rank

Blindness: an item carries id, kind, question, reference_solution, reference_intermediates
(problem-level V*), sample_text, exemplars and, for hit items only, hit_values. Nothing else.

Usage (from routeprog/): /usr/bin/python3 -I s0/audit_v2/build_audit_v2.py [--out DIR]
                         [--blind-key KEY.json] [--new-blind-seed]
Standard library only; imports routeprog/src/rp_cert.py (not modified).
"""
import argparse
import collections
import csv
import gzip
import hashlib
import json
import os
import random
import secrets
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)
import rp_cert as c  # noqa: E402
import build_exclusions as bx  # noqa: E402

SEED = 20261128
BLIND_BITS = 128
CERT_SHA256 = "78644a7fff3f04f2a393481f2b448aec04cd2389cb98dadc8b123895330b9f1d"
N_CORRECT = 125
CAP_CORRECT = 2
N_HITS = 100
CAP_HITS = 1
BATCH = 25
FLOOR = ("6e20", "1e21")
LARGE = ("1e22", "1e23")
SET_ORDER = {"G32": 0, "O16": 1}
TIER_ORDER = {"6e20": 0, "1e21": 1, "1e22": 2, "1e23": 3}
SEED_ORDER = {"orig": 0, "42": 1, "62746": 2}
CKPT = {"6e20": "delphi-6e20-2.9Bparams-29.9Btokens", "1e21": "delphi-1e21-3.4Bparams-46.3Btokens",
        "1e22": "delphi-1e22-9.7Bparams-160Btokens", "1e23": "delphi-1e23-25Bparams-628Btokens"}
ID_ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789"
ITEM_FIELDS_CORRECT = ("id", "kind", "question", "reference_solution", "reference_intermediates",
                       "sample_text", "exemplars")
ITEM_FIELDS_HITS = ITEM_FIELDS_CORRECT + ("hit_values",)
COUNTED = ("ok", "slip", "plan-only")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def canon(k):
    return (SET_ORDER[k[0]], TIER_ORDER[k[1]], SEED_ORDER[k[2]], int(k[3]), k[4])


def stratum_of(tier):
    return "floor" if tier in FLOOR else "large"


def checkpoint_name(tier, seed):
    return CKPT[tier] + ("" if seed == "orig" else "-seed" + seed)


def fstr(v):
    """Exact value as a short string: integers plainly, terminating decimals as decimals,
    other fractions as a/b (same as s0/audit/build_audit.py)."""
    if v is None:
        return None
    v = Fraction(v)
    if v.denominator == 1:
        return str(v.numerator)
    d = v.denominator
    while d % 2 == 0:
        d //= 2
    while d % 5 == 0:
        d //= 5
    if d == 1:
        s = "%.12f" % float(v)
        return s.rstrip("0").rstrip(".")
    return "%d/%d" % (v.numerator, v.denominator)


def num_str(num, sign=1):
    s = fstr(sign * num.raw)
    return s + "%" if num.pct else s


def render(ast, top=True):
    k = ast[0]
    if k == "n":
        return num_str(ast[1])
    if k == "u":
        return "-" + render(ast[1], False)
    s = "%s %s %s" % (render(ast[2], False), ast[1], render(ast[3], False))
    return s if top else "(" + s + ")"


def sample_cut(text):
    """The sample as the human sees it: cut at the first P3 stop string, then at the end of the
    line that holds the first strict answer match (#### <number>)."""
    y = c.cut_sample(text)
    m = c._STRICT.search(y)
    if m is not None:
        e = y.find("\n", m.end())
        y = y if e < 0 else y[:e]
    return y.strip()


def _body(text):
    y = c.cut_sample(text)
    m = c._STRICT.search(y)
    return (y if m is None else y[:m.start()]).replace("\x01", " ")


def step_record(body, st, status, u):
    lo = body.rfind("\n", 0, st.pos) + 1
    hi = body.find("\n", st.pos)
    line = body[lo:] if hi < 0 else body[lo:hi]
    try:
        expr = render(st.ast)
    except RecursionError:
        expr = "<runaway expression>"
    rec = {"line": line.strip()[:400], "kind": st.kind, "expr": expr[:400],
           "written": [num_str(nm, sg) for nm, sg in st.written][:4], "status": status,
           "exact": fstr(u)}
    if st.alt is not None:
        try:
            rec["alt_expr"] = render(st.alt)[:400]
        except RecursionError:
            rec["alt_expr"] = "<runaway expression>"
    return rec


def step_records(text, trace):
    body = _body(text)
    return [step_record(body, st, status, u) for st, status, u in trace]


def hit_attribution(text, prob):
    """Which V* values the certificate counts as hit, and the counted step that first put the
    hitting value into P. The certificate is used as a black box: a milestone is hit iff the
    certificate of the one-milestone problem has hits = 1, and the producing step is the smallest
    max_steps at which that holds (P only grows with the number of counted steps)."""
    tr = []
    full = c.certify(text, prob, trace=tr)
    counted = [(st, status, u) for st, status, u in tr if status in COUNTED]
    body = _body(text)
    out = []
    for ms in prob.vstar:
        single = prob._replace(vstar=(ms,), k=1)
        if c.certify(text, single).hits != 1:
            continue
        lo, hi = 1, len(counted)
        if c.certify(text, single, max_steps=hi).hits != 1:
            raise RuntimeError("hit of %s not reproduced with max_steps = number of counted steps" % ms.v)
        while lo < hi:
            mid = (lo + hi) // 2
            if c.certify(text, single, max_steps=mid).hits == 1:
                hi = mid
            else:
                lo = mid + 1
        st, status, u = counted[lo - 1]
        rec = step_record(body, st, status, u)
        rec["step_no"] = lo
        rec["via"] = "value" if c.milestone_hit(ms, {u}) else "exact-reading"
        out.append({"value": fstr(ms.v), "rounded_milestone": bool(ms.rounded), "step": rec})
    if len(out) != full.hits:
        raise RuntimeError("hit attribution found %d hits, certificate says %d" % (len(out), full.hits))
    return out


def load_problems(data_dir):
    rows = [json.loads(l) for l in open(os.path.join(data_dir, "gsm8k_delphi.jsonl"), encoding="utf-8")]
    hints = {}
    for l in open(os.path.join(data_dir, "gsm8k_solution_hints.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        hints[str(r["problem_id"])] = r["full_hint"]
    probs, meta = {}, {}
    for r in rows:
        pid = str(r["problem_id"])
        probs[pid] = c.build_problem(r, hints[pid])
        # the gold line as GSM8K writes it (four problems write a thousands separator)
        meta[pid] = {"question": r["question"], "answer": str(r["metadata"]["answer_line"]),
                     "exemplars": r["metadata"]["exemplar_prefix"], "hint": hints[pid]}
    return probs, meta


def load_pool(path):
    out = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out[(r["set"], r["tier"], r["seed"], str(r["pid"]), int(r["i"]))] = r["text"]
    return out


def check_against_backtest(idx, path):
    """The population index must agree with the backtest sample table on every readout."""
    n = bad = 0
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["set"] == "O_b":
                continue
            k = (r["set"], r["tier"], r["seed"], r["pid"], int(r["i"]))
            x = idx.get(k)
            n += 1
            if x is None or (x["E"], x["hits"], x["k"], x["channel"]) != (r["E"], r["hits"], r["k"], r["channel"]):
                bad += 1
    if bad or n != len(idx):
        sys.exit("population index disagrees with s0/backtest/samples.csv.gz: %d of %d rows (index %d)"
                 % (bad, n, len(idx)))
    return n


def walk(order, idx, cap, limit=None):
    """Greedy pass over a shuffled order. Returns (status per key, accepted keys)."""
    per_prob = collections.Counter()
    seen_text = set()
    status, acc = [], []
    for k in order:
        pid, h = k[3], idx[k]["h"]
        if limit is not None and len(acc) >= limit:
            status.append("beyond")
        elif per_prob[pid] >= cap:
            status.append("cap")
        elif (pid, h) in seen_text:
            status.append("dup")
        else:
            per_prob[pid] += 1
            seen_text.add((pid, h))
            acc.append(k)
            status.append("in")
    return status, acc


def make_ids(n, rng, length, taken):
    ids = []
    while len(ids) < n:
        s = "".join(rng.choice(ID_ALPHABET) for _ in range(length))
        if s not in taken:
            taken.add(s)
            ids.append(s)
    return ids


def load_blind_seed(path):
    """The blind seed stored in an existing key, or None if there is no such key / no seed in it."""
    if not path or not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        v = json.load(f).get("_meta", {}).get("blind_seed")
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < (1 << BLIND_BITS):
        sys.exit("blind seed in %s is not a %d-bit integer" % (path, BLIND_BITS))
    return v


def verify_sources(items, key_of, data_dir):
    """Question, reference solution and exemplars of every item equal the source data."""
    src = {}
    for line in open(os.path.join(data_dir, "gsm8k_delphi.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        src[str(r["problem_id"])] = r
    test = [json.loads(l) for l in open(os.path.join(data_dir, "gsm8k_test.jsonl"), encoding="utf-8")]
    bad = []
    for it in items:
        pid = key_of[it["id"]]["problem_id"]
        s = src[pid]
        if it["question"] != s["question"] or test[int(pid)]["question"] != s["question"]:
            bad.append((it["id"], "question"))
        if it["exemplars"].strip() != s["metadata"]["exemplar_prefix"].strip():
            bad.append((it["id"], "exemplars"))
        if it["reference_solution"] != test[int(pid)]["answer"]:
            bad.append((it["id"], "reference_solution"))
    return bad


def page_shape(items):
    blocks, block_idx, out = [], {}, []
    for it in items:
        ex = it["exemplars"]
        if ex not in block_idx:
            block_idx[ex] = len(blocks)
            blocks.append(ex)
        o = {"id": it["id"], "kind": it["kind"], "question": it["question"],
             "reference_solution": it["reference_solution"],
             "reference_intermediates": it["reference_intermediates"],
             "sample_text": it["sample_text"], "ex": block_idx[ex]}
        if it["kind"] == "hits":
            o["hit_values"] = it["hit_values"]
        out.append(o)
    return {"items": out, "exemplars": blocks}


def empty_label(it):
    if it["kind"] == "hits":
        return {"hits": {v: "" for v in it["hit_values"]}, "note": ""}
    return {"genuine": "", "same_route": "", "note": ""}


def dump(obj, path, compact=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        if compact:
            json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
        else:
            json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(path + ".tmp", path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "s0", "data"))
    ap.add_argument("--pool", default=os.path.join(HERE, "pool"))
    ap.add_argument("--exclusions", default=os.path.join(HERE, "exclusions.json"))
    ap.add_argument("--old-key", default=os.path.join(ROOT, "s0", "audit", "audit_key.json"))
    ap.add_argument("--backtest", default=os.path.join(ROOT, "s0", "backtest", "samples.csv.gz"))
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--blind-key", default=None,
                    help="key file whose _meta.blind_seed is reused (default: <out>/audit_v2_key.json)")
    ap.add_argument("--new-blind-seed", action="store_true",
                    help="generate a new blind seed (new ids, batch codes and orders) even if a key exists")
    a = ap.parse_args(argv)

    if sha256_file(c.__file__) != CERT_SHA256:
        sys.exit("src/rp_cert.py is not the frozen rp-cert-1.1 module")
    probs, pmeta = load_problems(a.data)
    idx = bx.load_index(os.path.join(a.pool, "index.csv.gz"))
    n_pop = check_against_backtest(idx, a.backtest)
    excluded = bx.load_excluded(a.exclusions, idx)
    texts = load_pool(os.path.join(a.pool, "pool_correct.jsonl.gz"))
    texts.update(load_pool(os.path.join(a.pool, "pool_hits.jsonl.gz")))

    def eligible(kind, stratum):
        tiers = FLOOR if stratum == "floor" else LARGE
        if kind == "correct":
            ks = [k for k, r in idx.items() if r["E"] == "1" and int(r["k"]) > 0 and k[1] in tiers]
        else:
            ks = [k for k, r in idx.items()
                  if r["E"] == "0" and int(r["k"]) > 0 and int(r["hits"]) >= 1 and k[1] in tiers]
        return sorted(ks, key=canon), sorted((k for k in ks if k not in excluded), key=canon)

    blind_seed = None if a.new_blind_seed else load_blind_seed(
        a.blind_key or os.path.join(a.out, "audit_v2_key.json"))
    blind_seed_origin = "reused from an existing key"
    if blind_seed is None:
        blind_seed = secrets.randbits(BLIND_BITS)
        blind_seed_origin = "newly generated"

    rng = random.Random(SEED)                 # public stream: selection only
    pools, orders, statuses, accepted = {}, {}, {}, {}
    for name, kind, stratum, cap in (("floor", "correct", "floor", CAP_CORRECT),
                                     ("large", "correct", "large", CAP_CORRECT),
                                     ("hits", "hits", "floor", CAP_HITS)):
        allk, el = eligible(kind, stratum)
        order = list(el)
        rng.shuffle(order)
        st, acc = walk(order, idx, cap, limit=N_HITS if name == "hits" else None)
        pools[name] = {"eligible_before_exclusion": len(allk), "eligible": len(el),
                       "problems_eligible": len(set(k[3] for k in el)), "accepted": len(acc)}
        orders[name], statuses[name], accepted[name] = order, st, acc
    for name, need in (("floor", N_CORRECT), ("large", N_CORRECT), ("hits", N_HITS)):
        if len(accepted[name]) < need:
            sys.exit("stratum %s: only %d samples can be accepted, %d needed" % (name, len(accepted[name]), need))
    accepted["hits"] = accepted["hits"][:N_HITS]
    del rng                                   # nothing below may draw from the public stream
    brng = random.Random(blind_seed)          # blinding stream: ids, codes, shown orders

    old_ids = set()
    if os.path.exists(a.old_key):
        old_ids = set(i for i in json.load(open(a.old_key, encoding="utf-8")) if not i.startswith("_"))
    taken = set(old_ids)
    seq = accepted["floor"] + accepted["large"] + accepted["hits"]
    id_of = dict(zip(seq, make_ids(len(seq), brng, 8, taken)))

    def build(k, kind):
        text = texts[k]
        pid = k[3]
        prob, pm = probs[pid], pmeta[pid]
        tr = []
        cert = c.certify(text, prob, trace=tr)
        row = idx[k]
        if (str(int(bool(cert.E))), str(cert.hits), str(cert.k), cert.channel) != (
                row["E"], row["hits"], row["k"], row["channel"]):
            sys.exit("certificate of %s differs from the population index" % (k,))
        if bool(cert.E) != bool(c.grade(c.cut_sample(text), prob.gold)):
            sys.exit("grader mismatch at %s" % (k,))
        st = sample_cut(text)
        if hashlib.sha256(st.encode("utf-8")).hexdigest()[:20] != row["h"]:
            sys.exit("shown text of %s differs from the population index" % (k,))
        impl = c.certify(text, prob, implicit=True)
        item = {"id": id_of[k], "kind": kind, "question": pm["question"],
                "reference_solution": pm["hint"].rstrip() + "\n#### " + pm["answer"],
                "reference_intermediates": [fstr(ms.v) for ms in prob.vstar],
                "sample_text": st, "exemplars": pm["exemplars"]}
        key = {"kind": kind, "stratum": stratum_of(k[1]), "set": k[0], "tier": k[1], "seed": k[2],
               "checkpoint": checkpoint_name(k[1], k[2]), "problem_id": pid, "sample_index": k[4],
               "certificate": {"E": bool(cert.E), "channel": cert.channel, "g": cert.g,
                               "hits": cert.hits, "k": cert.k, "derived": bool(cert.derived),
                               "exec": cert.exec,
                               "exec_local": (cert.n_loc / cert.n_eq) if cert.n_eq else None,
                               "n_eq": cert.n_eq, "n_ok": cert.n_ok, "n_loc": cert.n_loc,
                               "n_parsed": cert.n_parsed, "has_answer": bool(cert.has_answer)},
               "variant_implicit": {"channel": impl.channel, "g": impl.g,
                                    "derived": bool(impl.derived), "n_impl": impl.n_impl},
               "answer_value": fstr(c.answer_value(c.cut_sample(text))),
               "vstar": [fstr(ms.v) for ms in prob.vstar],
               "steps": step_records(text, tr),
               "sample_text_sha256": hashlib.sha256(st.encode("utf-8")).hexdigest()}
        if kind == "hits":
            ha = hit_attribution(text, prob)
            vals = [h["value"] for h in ha]
            if len(set(vals)) != len(vals):
                sys.exit("two hit milestones of %s print alike" % (k,))
            item["hit_values"] = vals
            key["hit_values"] = vals
            key["hit_steps"] = {h["value"]: dict(h["step"], rounded_milestone=h["rounded_milestone"])
                                for h in ha}
        fields = ITEM_FIELDS_HITS if kind == "hits" else ITEM_FIELDS_CORRECT
        assert tuple(item) == fields
        return item, key

    key_correct, key_hits = collections.OrderedDict(), collections.OrderedDict()
    base_items, ext_items = [], {"floor": [], "large": []}
    for name in ("floor", "large"):
        for rank, k in enumerate(accepted[name]):
            item, key = build(k, "correct")
            batch = 0 if rank < N_CORRECT else 1 + (rank - N_CORRECT) // BATCH
            key["rank_in_stratum"] = rank
            key["batch"] = batch
            key_correct[item["id"]] = key
            (base_items if batch == 0 else ext_items[name]).append(item)
    hit_items = []
    for k in accepted["hits"]:
        item, key = build(k, "hits")
        key_hits[item["id"]] = key
        hit_items.append(item)

    brng.shuffle(base_items)
    brng.shuffle(hit_items)
    items = base_items + hit_items

    batches = collections.OrderedDict()
    for name in ("floor", "large"):
        n_b = (len(ext_items[name]) + BATCH - 1) // BATCH
        for b, code in enumerate(make_ids(n_b, brng, 6, taken), start=1):
            batches[code] = {"stratum": name, "batch": b,
                             "_items": list(ext_items[name][(b - 1) * BATCH:b * BATCH])}
    for b in batches.values():                # shown order inside a batch file: not the reserve rank
        brng.shuffle(b["_items"])
        b["ids"] = [it["id"] for it in b["_items"]]

    key_all = dict(key_correct)
    key_all.update(key_hits)
    every = items + [it for b in batches.values() for it in b["_items"]]
    bad = verify_sources(every, key_all, a.data)
    if bad:
        sys.exit("source check failed: %s" % bad[:10])
    for it in every:
        want = ITEM_FIELDS_HITS if it["kind"] == "hits" else ITEM_FIELDS_CORRECT
        if tuple(it) != want:
            sys.exit("item %s has unexpected fields" % it["id"])

    out = a.out
    p_items = os.path.join(out, "audit_v2_items.json")
    p_page = os.path.join(out, "page", "audit_v2_page_data.json")
    p_tmpl = os.path.join(out, "audit_v2_labels_template.json")
    p_key = os.path.join(out, "audit_v2_key.json")
    dump(items, p_items)
    dump(page_shape(items), p_page, compact=True)
    dump(collections.OrderedDict((it["id"], empty_label(it)) for it in items), p_tmpl)
    ext_hashes = collections.OrderedDict()
    rdir = os.path.join(out, "reserve")
    for code, b in batches.items():
        its = b.pop("_items")
        obj = page_shape(its)
        obj["labels_template"] = collections.OrderedDict((it["id"], empty_label(it)) for it in its)
        p = os.path.join(rdir, "ext_%s.json" % code)
        dump(obj, p, compact=True)
        ext_hashes[code] = sha256_file(p)
        b["file"] = "reserve/ext_%s.json" % code
        b["sha256"] = ext_hashes[code]
    # stale batch files of an earlier build (other codes) are removed after the new ones exist
    keep = set("ext_%s.json" % code for code in batches)
    for f in sorted(os.listdir(rdir)) if os.path.isdir(rdir) else ():
        if f.startswith("ext_") and f.endswith(".json") and f not in keep:
            os.remove(os.path.join(rdir, f))

    def reserve(name):
        return [[k[0], k[1], k[2], k[3], k[4], s, id_of.get(k) if s == "in" else None]
                for k, s in zip(orders[name], statuses[name])]

    counts = collections.OrderedDict()
    for name in ("floor", "large"):
        base = [k for k in key_correct.values() if k["stratum"] == name and k["batch"] == 0]
        counts[name] = {
            "gate_items": len(base),
            "problems": len(set(k["problem_id"] for k in base)),
            "by_checkpoint": dict(sorted(collections.Counter(
                "%s/%s/%s" % (k["tier"], k["seed"], k["set"]) for k in base).items())),
            "reserve_accepted": pools[name]["accepted"] - len(base),
            "reserve_batches": sum(1 for b in batches.values() if b["stratum"] == name),
        }
        counts[name].update(pools[name])
    counts["hits"] = {
        "items": len(key_hits), "problems": len(set(k["problem_id"] for k in key_hits.values())),
        "hit_values": sum(len(k["hit_values"]) for k in key_hits.values()),
        "by_checkpoint": dict(sorted(collections.Counter(
            "%s/%s/%s" % (k["tier"], k["seed"], k["set"]) for k in key_hits.values()).items())),
    }
    counts["hits"].update(pools["hits"])
    ex_meta = json.load(open(a.exclusions, encoding="utf-8"))["_meta"]
    key_out = collections.OrderedDict()
    key_out["_meta"] = {
        "built_by": os.path.basename(__file__),
        "build_script_sha256": sha256_file(os.path.abspath(__file__)),
        "seed": SEED,
        "blind_seed": blind_seed,
        "rng": "public random.Random(seed) stream (selection only): shuffle floor-correct, shuffle "
               "large-correct, shuffle floor-hits (each from the canonical order). Secret "
               "random.Random(blind_seed) stream (blind_seed = secrets.randbits(128), stored only "
               "in this key): item ids, shuffle gate items, shuffle hit items, batch codes, item "
               "order inside each reserve batch file",
        "parameters": {"n_correct_per_stratum": N_CORRECT, "cap_correct_per_problem_stratum": CAP_CORRECT,
                       "n_hits": N_HITS, "cap_hits_per_problem": CAP_HITS, "batch": BATCH,
                       "floor_tiers": list(FLOOR), "large_tiers": list(LARGE)},
        "cert_version": c.CERT_VERSION,
        "cert_sha256": sha256_file(c.__file__),
        "population": "G32 (sampler seed 1) and O16 (sampler seed 0), ten checkpoints, "
                      "223 problems with k > 0",
        "population_samples": n_pop,
        "exclusions_sha256": sha256_file(a.exclusions),
        "exclusions_population_samples_excluded": ex_meta["counts"]["population_samples_excluded"],
        "pool_sha256": {f: sha256_file(os.path.join(a.pool, f)) for f in
                        ("index.csv.gz", "pool_correct.jsonl.gz", "pool_hits.jsonl.gz")},
        "data_sha256": {f: sha256_file(os.path.join(a.data, f)) for f in
                        ("gsm8k_delphi.jsonl", "gsm8k_solution_hints.jsonl", "gsm8k_test.jsonl")},
        "backtest_samples_sha256": sha256_file(a.backtest),
        "items_sha256": sha256_file(p_items),
        "page_data_sha256": sha256_file(p_page),
        "labels_template_sha256": sha256_file(p_tmpl),
        "old_ids_avoided": len(old_ids),
        "item_fields": {"correct": list(ITEM_FIELDS_CORRECT), "hits": list(ITEM_FIELDS_HITS)},
        "counts": counts,
    }
    key_out["correct"] = key_correct
    key_out["hits"] = key_hits
    key_out["extension_batches"] = batches
    key_out["reserve_order"] = {"columns": ["set", "tier", "seed", "problem_id", "sample_index",
                                            "status (in / cap / dup / beyond)", "id"],
                                "floor": reserve("floor"), "large": reserve("large"),
                                "hits": reserve("hits")}
    dump(key_out, p_key)
    print(json.dumps(counts, indent=1))
    print("blind seed: %s (value not printed; stored in the key only)" % blind_seed_origin)
    for p in (p_items, p_key, p_tmpl, p_page):
        print(sha256_file(p), os.path.relpath(p, out))
    for code, h in sorted(ext_hashes.items()):      # sorted: the batch order would show the stratum
        print(h, "reserve/ext_%s.json" % code)
    return 0


if __name__ == "__main__":
    sys.exit(main())
