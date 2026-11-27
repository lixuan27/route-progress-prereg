"""Tests for the human-audit gate set v2 of the route certificate (routeprog/s0/audit_v2).

score_audit_v2.py is tested on synthetic keys and labels with hand-computed rates; the built set
is checked for blinding, exclusions, stratum counts, per-problem caps, consistency with rp_cert
and byte-identical rebuilds (with the blind seed stored in the key). No test prints a sample text
or the blind seed.
Run: /usr/bin/python3 -m pytest -q tests/test_audit_score_v2.py ; echo rc=$?
"""
import collections
import contextlib
import hashlib
import io
import json
import os
import random
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
A2 = os.path.join(ROOT, "s0", "audit_v2")
A1 = os.path.join(ROOT, "s0", "audit")
DATA = os.path.join(ROOT, "s0", "data")
sys.path.insert(0, A2)
sys.path.insert(0, os.path.join(ROOT, "src"))
import rp_cert as c  # noqa: E402
import build_audit_v2 as b2  # noqa: E402
import build_exclusions as bx  # noqa: E402
import score_audit_v2 as sa  # noqa: E402

KEY_PATH = os.path.join(A2, "audit_v2_key.json")
ITEMS_PATH = os.path.join(A2, "audit_v2_items.json")
PAGE_PATH = os.path.join(A2, "page", "audit_v2_page_data.json")
TMPL_PATH = os.path.join(A2, "audit_v2_labels_template.json")
EXCL_PATH = os.path.join(A2, "exclusions.json")


def close(a, b, tol=1e-4):
    return a is not None and b is not None and abs(a - b) <= tol


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# ---------------------------------------------------------------------------------------------
# synthetic keys
# ---------------------------------------------------------------------------------------------

def synth(spec, n_ext=None, hits=()):
    """spec: rows (stratum, batch, channel, implicit channel, genuine, same_route, count).
    Returns (key, labels). hits: rows (hit values, labels)."""
    key = {"_meta": {}, "correct": {}, "hits": {}, "extension_batches": {}}
    labels = {}
    rank = collections.Counter()
    n = 0
    for stratum, batch, ch, ich, g, s, cnt in spec:
        for _ in range(cnt):
            iid = "c%04d" % n
            n += 1
            key["correct"][iid] = {"stratum": stratum, "batch": batch, "rank_in_stratum": rank[stratum],
                                   "certificate": {"channel": ch}, "variant_implicit": {"channel": ich}}
            rank[stratum] += 1
            if g is not None:
                labels[iid] = {"genuine": g, "same_route": s, "note": ""}
    for iid, r in key["correct"].items():
        if r["batch"] > 0:
            code = "%s%d" % (r["stratum"][0], r["batch"])
            key["extension_batches"].setdefault(
                code, {"stratum": r["stratum"], "batch": r["batch"], "ids": []})["ids"].append(iid)
    for j, (vals, labs) in enumerate(hits):
        iid = "h%04d" % j
        key["hits"][iid] = {"hit_values": list(vals)}
        if labs is not None:
            labels[iid] = {"hits": dict(zip(vals, labs)), "note": ""}
    return key, labels


BASE = [
    # floor gate items: 3 是 (1 certified), 40 否 (2 certified), 2 不确定
    ("floor", 0, "ref", "ref", "是", "是", 1),
    ("floor", 0, "unsup", "alt", "是", "", 2),
    ("floor", 0, "unsup", "unsup", "否", "", 38),
    ("floor", 0, "alt", "alt", "否", "", 2),
    ("floor", 0, "unsup", "unsup", "不确定", "", 2),
    # large gate items: 50 是 (44 certified, 6 missed of which 4 certified under implicit), 5 否
    ("large", 0, "ref", "ref", "是", "是", 30),
    ("large", 0, "ref", "ref", "是", "否", 2),
    ("large", 0, "alt", "alt", "是", "否", 10),
    ("large", 0, "alt", "alt", "是", "是", 2),
    ("large", 0, "unsup", "alt", "是", "", 4),
    ("large", 0, "unsup", "unsup", "是", "", 2),
    ("large", 0, "ref", "ref", "否", "", 1),
    ("large", 0, "unsup", "unsup", "否", "", 4),
]


def test_wilson_known_values():
    lo, hi = sa.wilson(0, 10)
    assert lo == 0.0 and close(hi, 0.27753)
    lo, hi = sa.wilson(5, 10)
    assert close(lo, 0.23659) and close(hi, 0.76341)
    lo, hi = sa.wilson(10, 10)
    assert close(lo, 0.72247) and hi == 1.0
    lo, hi = sa.wilson(1, 20)
    assert close(lo, 0.00888, 2e-5) and close(hi, 0.23613, 2e-5)
    assert sa.wilson(0, 0) == (None, None)


def test_wilson_matches_scipy():
    try:
        from scipy.stats import binomtest
    except Exception:                                # scipy is optional
        return
    for k, n in ((0, 7), (1, 31), (5, 31), (2, 14), (13, 50), (49, 50), (3, 45), (8, 53)):
        ci = binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
        lo, hi = sa.wilson(k, n)
        assert close(lo, ci.low, 1e-6) and close(hi, ci.high, 1e-6), (k, n)


def test_rates_pooled_and_per_stratum():
    key, labels = synth(BASE)
    res = sa.score(key, labels, boot_b=50)["correct"]
    assert res["status"] == "complete" and res["n_scored_items"] == 100
    assert res["extension"]["batches_used"] == {"floor": 0, "large": 0}
    d = res["variants"]["default"]
    p = d["groups"]["pooled"]
    assert (p["n_yes"], p["n_no"], p["n_unsure"]) == (53, 45, 2)
    assert (p["miss"]["k"], p["miss"]["n"]) == (8, 53)            # 2 floor + 6 large
    assert (p["false"]["k"], p["false"]["n"]) == (3, 45)          # 2 floor + 1 large
    assert tuple(p["miss"]["wilson95"]) == sa.wilson(8, 53)
    assert tuple(p["false"]["wilson95"]) == sa.wilson(3, 45)
    f, l = d["groups"]["floor"], d["groups"]["large"]
    assert (f["miss"]["k"], f["miss"]["n"], f["false"]["k"], f["false"]["n"]) == (2, 3, 2, 40)
    assert (l["miss"]["k"], l["miss"]["n"], l["false"]["k"], l["false"]["n"]) == (6, 50, 1, 5)
    assert f["n_unsure"] == 2 and f["channel_by_human"]["unsup"] == {"yes": 2, "no": 38, "unsure": 2}
    # 8/53 = 0.151 > 0.10 and 3/45 = 0.067 > 0.05
    assert d["criteria"] == {"miss": "failed", "false": "failed"} and d["passed"] is False
    # implicit variant: 2 + 4 of the missed items become alt -> miss 2/53; false unchanged
    i = res["variants"]["implicit"]
    assert (i["groups"]["pooled"]["miss"]["k"], i["groups"]["pooled"]["miss"]["n"]) == (2, 53)
    assert i["criteria"] == {"miss": "passed", "false": "failed"} and i["passed"] is False
    # ref/alt against same_route (large): ref 30 是 / 2 否, alt 2 是 / 10 否
    ra = l["route_agreement"]
    assert (ra["ref_yes"], ra["ref_no"], ra["alt_yes"], ra["alt_no"]) == (30, 2, 2, 10)
    assert (ra["k"], ra["n"]) == (40, 44)


def test_pass_case_and_threshold_edges():
    spec = [("large", 0, "ref", "ref", "是", "", 18), ("large", 0, "unsup", "unsup", "是", "", 2),
            ("floor", 0, "unsup", "unsup", "否", "", 19), ("floor", 0, "alt", "alt", "否", "", 1)]
    key, labels = synth(spec)
    d = sa.score(key, labels, boot_b=50)["correct"]["variants"]["default"]
    # exactly on the thresholds: 2/20 = 0.10 and 1/20 = 0.05 pass (<=)
    assert d["criteria"] == {"miss": "passed", "false": "passed"} and d["passed"] is True
    spec[1] = ("large", 0, "unsup", "unsup", "是", "", 3)
    key, labels = synth(spec)
    d = sa.score(key, labels, boot_b=50)["correct"]["variants"]["default"]
    assert d["criteria"]["miss"] == "failed" and d["passed"] is False


def test_incomplete_base_gives_no_rate():
    key, labels = synth(BASE + [("floor", 0, "unsup", "unsup", None, "", 3)])
    res = sa.score(key, labels, boot_b=50)["correct"]
    assert res["status"] == "incomplete" and res["n_missing"] == 3 and res["variants"] == {}
    labels["c0000"]["genuine"] = ""                  # an empty string is also "not labelled"
    assert sa.score(key, labels, boot_b=50)["correct"]["n_missing"] == 4


def _ext_spec(no_base, floor_batches, large_batches=(), yes_base=30):
    """floor gate: no_base 否 + rest 是-free filler (不确定); large gate: yes_base 是."""
    spec = [("floor", 0, "unsup", "unsup", "否", "", no_base),
            ("floor", 0, "unsup", "unsup", "不确定", "", 5),
            ("large", 0, "ref", "ref", "是", "", yes_base)]
    for b, (n_no, labelled) in enumerate(floor_batches, start=1):
        spec.append(("floor", b, "unsup", "unsup", "否" if labelled else None, "", n_no))
        spec.append(("floor", b, "unsup", "unsup", "不确定" if labelled else None, "", 25 - n_no))
    for b, (n_yes, labelled) in enumerate(large_batches, start=1):
        spec.append(("large", b, "ref", "ref", "是" if labelled else None, "", n_yes))
        spec.append(("large", b, "ref", "ref", "不确定" if labelled else None, "", 25 - n_yes))
    return spec


def test_extension_pending_then_included():
    # 12 否 in the gate set: the rule calls for floor batch 1, which is not labelled yet
    key, labels = synth(_ext_spec(12, [(6, False), (5, False)]))
    res = sa.score(key, labels, boot_b=50)["correct"]
    assert res["status"] == "extension_pending" and res["variants"] == {}
    assert [p["stratum_code"] for p in res["extension"]["pending"]] == ["f1"]
    assert res["extension"]["pending"][0]["n_unlabelled"] == 25
    assert res["label_counts"]["no"] == 12
    # batch 1 labelled: 12 + 6 = 18 < 20 -> batch 2 is called next
    key, labels = synth(_ext_spec(12, [(6, True), (5, False)]))
    res = sa.score(key, labels, boot_b=50)["correct"]
    assert res["status"] == "extension_pending"
    assert [p["stratum_code"] for p in res["extension"]["pending"]] == ["f2"]
    # both labelled: 23 否, both criteria determined; 25 + 25 items were added
    key, labels = synth(_ext_spec(12, [(6, True), (5, True)]))
    res = sa.score(key, labels, boot_b=50)["correct"]
    assert res["status"] == "complete" and res["extension"]["batches_used"] == {"floor": 2, "large": 0}
    assert res["n_scored_items"] == 12 + 5 + 30 + 50
    d = res["variants"]["default"]
    assert (d["groups"]["pooled"]["false"]["k"], d["groups"]["pooled"]["false"]["n"]) == (0, 23)
    assert d["criteria"] == {"miss": "passed", "false": "passed"} and d["passed"] is True
    assert [x["added_batch"] for x in res["extension"]["log"]] == ["f1", "f2"]


def test_extension_stops_when_count_reached():
    # 12 + 9 = 21 after batch 1: batch 2 is labelled but the rule does not call for it -> ignored
    key, labels = synth(_ext_spec(12, [(9, True), (25, True)]))
    res = sa.score(key, labels, boot_b=50)["correct"]
    assert res["status"] == "complete" and res["extension"]["batches_used"]["floor"] == 1
    assert res["extension"]["ignored_labelled_reserve_items"] == 25
    assert res["variants"]["default"]["groups"]["pooled"]["false"]["n"] == 21
    # with enough labels in the gate set no reserve item is scored, labelled or not
    key, labels = synth(_ext_spec(20, [(25, True)]))
    res = sa.score(key, labels, boot_b=50)["correct"]
    assert res["extension"]["batches_used"] == {"floor": 0, "large": 0}
    assert res["n_scored_items"] == 55 and res["extension"]["ignored_labelled_reserve_items"] == 25


def test_extension_direction_and_both():
    # few 是 -> the LARGE reserve; few 否 -> the FLOOR reserve; both called in the same round
    key, labels = synth(_ext_spec(10, [(10, False)], [(10, False)], yes_base=10))
    res = sa.score(key, labels, boot_b=50)["correct"]
    assert res["status"] == "extension_pending"
    assert sorted(p["stratum_code"] for p in res["extension"]["pending"]) == ["f1", "l1"]
    key, labels = synth(_ext_spec(10, [(10, True)], [(10, True)], yes_base=10))
    res = sa.score(key, labels, boot_b=50)["correct"]
    assert res["status"] == "complete" and res["extension"]["batches_used"] == {"floor": 1, "large": 1}
    p = res["variants"]["default"]["groups"]["pooled"]
    assert (p["n_yes"], p["n_no"]) == (20, 20)
    # only 是 is short: the floor reserve is not touched
    key, labels = synth(_ext_spec(25, [(10, True)], [(12, True)], yes_base=10))
    res = sa.score(key, labels, boot_b=50)["correct"]
    assert res["extension"]["batches_used"] == {"floor": 0, "large": 1}


def test_undetermined_after_exhaustion_counts_as_not_passed():
    key, labels = synth(_ext_spec(5, [(4, True), (3, True)]))
    res = sa.score(key, labels, boot_b=50)["correct"]
    assert res["status"] == "complete" and res["extension"]["batches_used"]["floor"] == 2
    assert res["extension"]["reserve_exhausted"]["floor"] is True
    d = res["variants"]["default"]
    assert d["groups"]["pooled"]["false"]["n"] == 12 and d["groups"]["pooled"]["false"]["rate"] == 0.0
    assert d["criteria"] == {"miss": "passed", "false": "undetermined"} and d["passed"] is False
    # no reserve at all and no 否 item: 0/0 is undetermined, not a pass
    key, labels = synth([("large", 0, "ref", "ref", "是", "", 30)])
    d = sa.score(key, labels, boot_b=50)["correct"]["variants"]["default"]
    assert d["groups"]["pooled"]["false"]["rate"] is None
    assert d["criteria"]["false"] == "undetermined" and d["passed"] is False


def test_hit_precision():
    hits = [(["12"], ["是"]), (["7", "3/5"], ["是", "否"]), (["40"], ["否"]), (["9"], ["不确定"]),
            (["5", "6"], ["是", ""]), (["8"], None)]
    key, labels = synth(BASE, hits=hits)
    # the hit set is incomplete: score() withholds every rate; the arithmetic is read with partial=True
    assert "precision" not in sa.score(key, labels, boot_b=50)["hits"]
    h = sa.score(key, labels, boot_b=2000, partial=True)["hits"]
    assert (h["n_items"], h["n_values"]) == (6, 8)
    assert (h["n_yes"], h["n_no"], h["n_unsure_values"], h["n_unlabelled_values"]) == (3, 2, 1, 2)
    assert h["n_items_with_unlabelled_value"] == 2 and h["complete"] is False
    assert (h["precision"]["k"], h["precision"]["n"]) == (3, 5) and close(h["precision"]["rate"], 0.6)
    assert tuple(h["precision"]["wilson95"]) == sa.wilson(3, 5)
    assert h["n_items_in_bootstrap"] == 4 and close(h["mean_item_precision"], (1 + 0.5 + 0 + 1) / 4)
    lo, hi = h["bootstrap95_item_cluster"]
    assert 0.0 <= lo < 0.6 < hi <= 1.0
    assert sa.score(key, labels, boot_b=2000, partial=True)["hits"]["bootstrap95_item_cluster"] == [lo, hi]


def test_hit_bootstrap_degenerate_and_cluster():
    assert sa.bootstrap_ci([(1, 1)] * 30, B=200) == (1.0, 1.0)
    assert sa.bootstrap_ci([(0, 2)] * 30, B=200) == (0.0, 0.0)
    assert sa.bootstrap_ci([], B=200) == (None, None)
    # same 50 % of values, but perfectly clustered by item: the cluster interval is wider than
    # the one from independent single-value items
    clustered = [(4, 4)] * 10 + [(0, 4)] * 10
    spread = [(1, 1)] * 40 + [(0, 1)] * 40
    lc, hc = sa.bootstrap_ci(clustered, B=4000)
    ls, hs = sa.bootstrap_ci(spread, B=4000)
    assert (hc - lc) > 1.5 * (hs - ls)


def test_label_errors():
    key, labels = synth(BASE, hits=[(["12", "7"], ["是", "否"])])
    for bad in ({"zzzz": {"genuine": "是"}},
                {"c0000": {"genuine": "yes"}},
                {"c0000": {"genuine": "是", "same_route": "maybe"}},
                {"c0000": {"hits": {"12": "是"}}},
                {"h0000": {"genuine": "是"}},
                {"h0000": {"hits": {"13": "是"}}},
                {"h0000": {"hits": {"12": "对"}}},
                ["not", "a", "dict"]):
        try:
            sa.normalise_labels(bad, key)
        except sa.LabelError:
            continue
        raise AssertionError("accepted bad labels: %r" % (bad,))
    cor, hit = sa.normalise_labels({"_comment": 1, "c0001": {"genuine": " 否 ", "same_route": None},
                                    "h0000": {"hits": {"7": "不确定"}}}, key)
    assert cor["c0001"] == {"genuine": "no", "same_route": None}
    assert hit["h0000"] == {"12": None, "7": "unsure"}


def test_cli_prints_label_hash_first_and_exit_codes():
    key, labels = synth(BASE, hits=[(["12"], ["是"])])
    with tempfile.TemporaryDirectory() as d:
        kp, lp, jp = (os.path.join(d, n) for n in ("key.json", "labels.json", "out.json"))
        json.dump(key, open(kp, "w"), ensure_ascii=False)
        json.dump(labels, open(lp, "w"), ensure_ascii=False)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = sa.main(["--labels", lp, "--key", kp, "--json", jp])
        out = buf.getvalue().splitlines()
        assert rc == 0
        assert out[0].startswith("labels sha256 " + sha(lp))
        assert json.load(open(jp))["labels_sha256"] == sha(lp)
        assert any(l.strip().startswith("DECISION default: NOT PASSED") for l in out)
        del labels["c0000"]
        json.dump(labels, open(lp, "w"), ensure_ascii=False)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = sa.main(["--labels", lp, "--key", kp])
        assert rc == 3 and "DECISION" not in buf.getvalue() and "miss " not in buf.getvalue()
        json.dump({"nope": {"genuine": "是"}}, open(lp, "w"), ensure_ascii=False)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            assert sa.main(["--labels", lp, "--key", kp]) == 2


# ---------------------------------------------------------------------------------------------
# the built set
# ---------------------------------------------------------------------------------------------

def _built():
    key = json.load(open(KEY_PATH, encoding="utf-8"))
    items = json.load(open(ITEMS_PATH, encoding="utf-8"))
    return key, items


def _key_tuple(r):
    return (r["set"], r["tier"], r["seed"], r["problem_id"], int(r["sample_index"]))


def test_counts_order_and_ids():
    key, items = _built()
    assert key["_meta"]["seed"] == 20261128 == b2.SEED
    assert key["_meta"]["cert_sha256"] == b2.CERT_SHA256 == sha(os.path.join(ROOT, "src", "rp_cert.py"))
    assert key["_meta"]["items_sha256"] == sha(ITEMS_PATH)
    assert key["_meta"]["exclusions_sha256"] == sha(EXCL_PATH)
    assert [it["kind"] for it in items] == ["correct"] * 250 + ["hits"] * 100
    base = {i: r for i, r in key["correct"].items() if r["batch"] == 0}
    assert set(it["id"] for it in items[:250]) == set(base)
    assert set(it["id"] for it in items[250:]) == set(key["hits"]) and len(key["hits"]) == 100
    cnt = collections.Counter(r["stratum"] for r in base.values())
    assert cnt == {"floor": 125, "large": 125}
    for r in key["correct"].values():
        assert r["stratum"] == ("floor" if r["tier"] in ("6e20", "1e21") else "large")
        assert r["tier"] in ("6e20", "1e21", "1e22", "1e23") and r["set"] in ("G32", "O16")
        assert r["seed"] == "orig" or r["tier"] != "1e23"
    for r in key["hits"].values():
        assert r["tier"] in ("6e20", "1e21") and r["stratum"] == "floor"
    # ids: 8 characters of the alphabet, unique, distinct from the v1 audit ids
    all_ids = list(key["correct"]) + list(key["hits"])
    assert len(set(all_ids)) == len(all_ids)
    assert all(len(i) == 8 and set(i) <= set(b2.ID_ALPHABET) for i in all_ids)
    old = set(i for i in json.load(open(os.path.join(A1, "audit_key.json"), encoding="utf-8"))
              if not i.startswith("_"))
    assert len(old) == 252 and not (old & set(all_ids))
    # the blocks are shuffled: neither stratum order nor reserve rank order survives
    strata = [key["correct"][it["id"]]["stratum"] for it in items[:250]]
    assert strata != sorted(strata) and strata != sorted(strata, reverse=True)
    ranks = [key["correct"][it["id"]]["rank_in_stratum"] for it in items[:250]]
    assert ranks != sorted(ranks)


def test_per_problem_caps_and_no_duplicate_text():
    key, items = _built()
    text = {it["id"]: it["sample_text"] for it in items}
    for stratum in ("floor", "large"):
        recs = [(i, r) for i, r in key["correct"].items() if r["stratum"] == stratum]
        # the cap holds for the gate items and stays true after any number of extension batches
        assert max(collections.Counter(r["problem_id"] for _, r in recs).values()) <= 2
        seen = set()
        for i, r in recs:
            k = (r["problem_id"], r["sample_text_sha256"])
            assert k not in seen
            seen.add(k)
        ranks = sorted(r["rank_in_stratum"] for _, r in recs)
        assert ranks == list(range(len(recs)))
        for _, r in recs:
            assert r["batch"] == (0 if r["rank_in_stratum"] < 125 else 1 + (r["rank_in_stratum"] - 125) // 25)
    assert max(collections.Counter(r["problem_id"] for r in key["hits"].values()).values()) == 1
    # no item repeats the shown text of a v1 (O_b) audit item of the same problem
    old = json.load(open(os.path.join(A1, "audit_key.json"), encoding="utf-8"))
    old_pairs = set((r["problem_id"], r["sample_text_sha256"]) for i, r in old.items() if not i.startswith("_"))
    for i, r in list(key["correct"].items()) + list(key["hits"].items()):
        assert (r["problem_id"], r["sample_text_sha256"]) not in old_pairs
    for i, t in text.items():
        r = key["correct"].get(i) or key["hits"][i]
        assert hashlib.sha256(t.encode("utf-8")).hexdigest() == r["sample_text_sha256"]


def test_exclusions_respected_and_reserve_is_the_whole_eligible_pool():
    key, _ = _built()
    idx = bx.load_index(os.path.join(A2, "pool", "index.csv.gz"))
    excluded = bx.load_excluded(EXCL_PATH, idx)
    ex = json.load(open(EXCL_PATH, encoding="utf-8"))
    assert len(excluded) == ex["_meta"]["counts"]["population_samples_excluded"] > 10000
    assert ex["_meta"]["counts"]["A_displayed_sample_r1"] == 264
    assert sum(1 for s in ex["samples"] if "A" in s[5]) == 264
    for r in list(key["correct"].values()) + list(key["hits"].values()):
        assert _key_tuple(r) in idx and _key_tuple(r) not in excluded
    ro = key["reserve_order"]
    for name, kind, tiers in (("floor", "correct", ("6e20", "1e21")), ("large", "correct", ("1e22", "1e23")),
                              ("hits", "hits", ("6e20", "1e21"))):
        keys = [(x[0], x[1], x[2], x[3], int(x[4])) for x in ro[name]]
        assert len(set(keys)) == len(keys) and not (set(keys) & excluded)
        if kind == "correct":
            want = set(k for k, r in idx.items() if r["E"] == "1" and k[1] in tiers and k not in excluded)
        else:
            want = set(k for k, r in idx.items()
                       if r["E"] == "0" and int(r["hits"]) >= 1 and k[1] in tiers and k not in excluded)
        assert set(keys) == want
        # the ids in the reserve order are exactly the accepted samples, in rank order
        acc = [x[6] for x in ro[name] if x[5] == "in"]
        if kind == "correct":
            byrank = sorted((r["rank_in_stratum"], i) for i, r in key["correct"].items() if r["stratum"] == name)
            assert acc == [i for _, i in byrank]
        else:
            assert set(acc) == set(key["hits"]) and len(acc) == 100
    # extension batches: consecutive slices of 25 of the accepted order
    for code, bt in key["extension_batches"].items():
        ids = bt["ids"]
        assert 1 <= len(ids) <= 25
        assert all(key["correct"][i]["stratum"] == bt["stratum"] and key["correct"][i]["batch"] == bt["batch"]
                   for i in ids)
        p = os.path.join(A2, bt["file"])
        assert sha(p) == bt["sha256"]
        obj = json.load(open(p, encoding="utf-8"))
        assert [it["id"] for it in obj["items"]] == ids == list(obj["labels_template"])
        assert bt["stratum"] not in code and "floor" not in bt["file"] and "large" not in bt["file"]
        assert len(code) == 6 and set(code) <= set(b2.ID_ALPHABET)
    # inside a batch file the items are not in reserve-rank order (drawn from the blind stream)
    in_rank_order = [[key["correct"][i]["rank_in_stratum"] for i in bt["ids"]] ==
                     sorted(key["correct"][i]["rank_in_stratum"] for i in bt["ids"])
                     for bt in key["extension_batches"].values() if len(bt["ids"]) >= 10]
    assert in_rank_order and not any(in_rank_order)


def test_items_are_blind():
    key, items = _built()
    allowed_c = {"id", "kind", "question", "reference_solution", "reference_intermediates",
                 "sample_text", "exemplars"}
    allowed_h = allowed_c | {"hit_values"}
    ext_items = []
    for bt in key["extension_batches"].values():
        ext_items += json.load(open(os.path.join(A2, bt["file"]), encoding="utf-8"))["items"]
    for it in items:
        assert set(it) == (allowed_h if it["kind"] == "hits" else allowed_c), sorted(it)
    page = json.load(open(PAGE_PATH, encoding="utf-8"))
    page_c = (allowed_c - {"exemplars"}) | {"ex"}
    for it in page["items"] + ext_items:
        assert set(it) == (page_c | {"hit_values"} if it["kind"] == "hits" else page_c), sorted(it)
    assert all(it["kind"] == "correct" for it in ext_items)
    assert set(page) == {"items", "exemplars"}
    # problem-level fields are the same for every item of a problem (nothing sample-specific leaks)
    by_prob = collections.defaultdict(set)
    for it in items:
        r = key["correct"].get(it["id"]) or key["hits"][it["id"]]
        by_prob[r["problem_id"]].add(json.dumps([it["question"], it["reference_solution"],
                                                 it["reference_intermediates"], it["exemplars"]]))
        assert len(it["reference_intermediates"]) == r["certificate"]["k"] > 0
    assert all(len(v) == 1 for v in by_prob.values())
    # the labels template mirrors the items and nothing else
    tmpl = json.load(open(TMPL_PATH, encoding="utf-8"))
    assert list(tmpl) == [it["id"] for it in items]
    for it in items:
        if it["kind"] == "hits":
            assert tmpl[it["id"]] == {"hits": {v: "" for v in it["hit_values"]}, "note": ""}
        else:
            assert tmpl[it["id"]] == {"genuine": "", "same_route": "", "note": ""}
    # no identifier of a checkpoint in any item string outside the sample itself
    for it in items:
        blob = json.dumps({k: v for k, v in it.items() if k != "sample_text"}, ensure_ascii=False)
        for word in ("delphi", "seed42", "62746", "G32", "O16", "6e20", "1e21", "1e22", "1e23"):
            assert word not in blob


def test_key_matches_certificate_and_population_index():
    key, items = _built()
    probs, pmeta = b2.load_problems(DATA)
    idx = bx.load_index(os.path.join(A2, "pool", "index.csv.gz"))
    texts = b2.load_pool(os.path.join(A2, "pool", "pool_correct.jsonl.gz"))
    texts.update(b2.load_pool(os.path.join(A2, "pool", "pool_hits.jsonl.gz")))
    shown = {it["id"]: it for it in items}
    n_hit_values = 0
    for iid, r in list(key["correct"].items()) + list(key["hits"].items()):
        k = _key_tuple(r)
        prob = probs[r["problem_id"]]
        text = texts[k]
        cert = c.certify(text, prob)
        assert prob.k > 0
        assert cert.channel == r["certificate"]["channel"] == idx[k]["channel"]
        assert cert.hits == r["certificate"]["hits"] == int(idx[k]["hits"])
        assert c.certify(text, prob, implicit=True).channel == r["variant_implicit"]["channel"]
        if iid in shown:
            assert shown[iid]["sample_text"] == b2.sample_cut(text)
            assert shown[iid]["reference_intermediates"] == [b2.fstr(m.v) for m in prob.vstar]
        if r["kind"] == "correct":
            assert cert.E and r["certificate"]["E"] is True and cert.channel in ("ref", "alt", "unsup")
            assert c.grade(c.cut_sample(text), prob.gold)
        else:
            assert not cert.E and cert.channel == "none" and cert.hits >= 1
            vals = r["hit_values"]
            assert shown[iid]["hit_values"] == vals and len(vals) == cert.hits
            assert set(vals) <= set(r["vstar"]) and set(r["hit_steps"]) == set(vals)
            # each listed value is a milestone that the certificate counts, and only those
            for ms in prob.vstar:
                single = prob._replace(vstar=(ms,), k=1)
                assert (c.certify(text, single).hits == 1) == (b2.fstr(ms.v) in vals)
            for v, st in r["hit_steps"].items():
                assert st["status"] in ("ok", "slip", "plan-only") and st["step_no"] >= 1 and st["line"]
            n_hit_values += len(vals)
    assert n_hit_values == key["_meta"]["counts"]["hits"]["hit_values"]


def test_page_data_equals_sources():
    key, items = _built()
    page = json.load(open(PAGE_PATH, encoding="utf-8"))
    assert key["_meta"]["page_data_sha256"] == sha(PAGE_PATH)
    src = {}
    for line in open(os.path.join(DATA, "gsm8k_delphi.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        src[str(r["problem_id"])] = r
    test = [json.loads(l) for l in open(os.path.join(DATA, "gsm8k_test.jsonl"), encoding="utf-8")]
    assert [p["id"] for p in page["items"]] == [it["id"] for it in items]
    assert len(set(page["exemplars"])) == len(page["exemplars"])
    for p, it in zip(page["items"], items):
        r = key["correct"].get(it["id"]) or key["hits"][it["id"]]
        s = src[r["problem_id"]]
        g = test[int(r["problem_id"])]
        assert p["question"] == it["question"] == s["question"] == g["question"]
        assert p["reference_solution"] == it["reference_solution"] == g["answer"]
        assert page["exemplars"][p["ex"]] == it["exemplars"]
        assert it["exemplars"].strip() == s["metadata"]["exemplar_prefix"].strip()
        assert p["sample_text"] == it["sample_text"] and p["kind"] == it["kind"]
        assert p.get("hit_values") == it.get("hit_values")
        # the sample is cut: nothing follows the first answer line, no P3 stop string inside
        m = c._STRICT.search(it["sample_text"])
        if m is not None:
            assert "\n" not in it["sample_text"][m.end():]
        assert c.cut_sample(it["sample_text"]) == it["sample_text"]


def test_rebuild_is_byte_identical():
    with tempfile.TemporaryDirectory() as d:
        with contextlib.redirect_stdout(io.StringIO()):
            bx.main(["--out", d])
        assert sha(os.path.join(d, "exclusions.json")) == sha(EXCL_PATH)
        with contextlib.redirect_stdout(io.StringIO()):
            assert b2.main(["--out", d, "--exclusions", os.path.join(d, "exclusions.json"),
                            "--blind-key", KEY_PATH]) == 0
        names = ["audit_v2_items.json", "audit_v2_key.json", "audit_v2_labels_template.json",
                 os.path.join("page", "audit_v2_page_data.json")]
        names += [os.path.join("reserve", f) for f in sorted(os.listdir(os.path.join(A2, "reserve")))]
        assert sorted(os.listdir(os.path.join(d, "reserve"))) == sorted(os.listdir(os.path.join(A2, "reserve")))
        for n in names:
            assert sha(os.path.join(d, n)) == sha(os.path.join(A2, n)), n
        # a second run in the same directory takes the seed from the key it finds there
        with contextlib.redirect_stdout(io.StringIO()):
            assert b2.main(["--out", d, "--exclusions", os.path.join(d, "exclusions.json")]) == 0
        for n in names:
            assert sha(os.path.join(d, n)) == sha(os.path.join(A2, n)), n


def test_real_key_scores_with_synthetic_labels():
    key, items = _built()
    tmpl = json.load(open(TMPL_PATH, encoding="utf-8"))
    res = sa.score(key, tmpl, boot_b=50)
    assert res["correct"]["status"] == "incomplete" and res["correct"]["n_missing"] == 250
    assert res["hits"]["n_unlabelled_values"] == res["hits"]["n_values"] >= 100
    # labels that agree with the certificate everywhere: miss = false = 0, hit precision 1
    lab = {}
    for it in items:
        if it["kind"] == "correct":
            ch = key["correct"][it["id"]]["certificate"]["channel"]
            lab[it["id"]] = {"genuine": "是" if ch in ("ref", "alt") else "否", "same_route": "", "note": ""}
        else:
            lab[it["id"]] = {"hits": {v: "是" for v in it["hit_values"]}, "note": ""}
    res = sa.score(key, lab, boot_b=50)
    d = res["correct"]["variants"]["default"]
    p = d["groups"]["pooled"]
    assert res["correct"]["status"] == "complete" and res["correct"]["n_scored_items"] == 250
    assert p["n_yes"] + p["n_no"] == 250 and p["n_yes"] >= 20 and p["n_no"] >= 20
    assert p["miss"]["k"] == 0 and p["false"]["k"] == 0 and d["passed"] is True
    assert d["groups"]["floor"]["n_items"] == 125 == d["groups"]["large"]["n_items"]
    assert res["hits"]["precision"]["rate"] == 1.0 and res["hits"]["complete"]
    # every item called 是: no 否 item, the floor reserve is called batch by batch
    lab_yes = {i: ({"genuine": "是"} if "genuine" in v else v) for i, v in lab.items()}
    res = sa.score(key, lab_yes, boot_b=50)["correct"]
    assert res["status"] == "extension_pending" and len(res["extension"]["pending"]) == 1
    code = res["extension"]["pending"][0]["stratum_code"]
    assert key["extension_batches"][code]["stratum"] == "floor" and key["extension_batches"][code]["batch"] == 1


def test_guideline_keeps_v1_and_examples_match_certificate():
    v1 = open(os.path.join(A1, "guideline_zh.md"), encoding="utf-8").read()
    v2 = open(os.path.join(A2, "guideline_zh.md"), encoding="utf-8").read()
    # every v1 rule and example line is kept verbatim (the one bullet that v2 extends is kept as a prefix)
    lines = v1.split("## 必填标签 genuine")[1].split("## 交回")[0].splitlines()
    kept = [l for l in lines if l.strip() and not l.startswith("## ")]
    missing = [l for l in kept if l not in v2]
    assert not missing, missing[:3]
    for word in ("例 7", "例 8", "例 9", "90 + 45 = 180", "规则 6", "## 命中标签 hits", "不确定"):
        assert word in v2

    def prob(q, sol, ans):
        return c.build_problem({"problem_id": "x", "question": q, "answer": ans,
                                "metadata": {"exemplar_prefix": ""}}, sol)
    # example 7: the certificate certifies it (substitution), the guideline says 否 -> a measured false
    p7 = prob("Sam earns $18 an hour and works 5 hours on Saturday. He already had $90 saved. "
              "How much money does he have now?",
              "He earns 18*5=<<18*5=90>>90 dollars.\nHe has 90+90=<<90+90=180>>180 dollars.", "180")
    t7 = " Sam earns 18 * 5 = 45 dollars on Saturday.\nNow he has 90 + 45 = 180 dollars.\n#### 180"
    assert c.certify(t7, p7).channel in ("ref", "alt")
    # example 8: both milestones are hit through wrong written results
    p8 = prob("Nina plants 6 rows of tulips with 8 tulips in each row. Rabbits eat 13 of them. "
              "How many tulips are left?",
              "Nina has 6*8=<<6*8=48>>48 tulips.\nThere are 48-13=<<48-13=35>>35 tulips left.", "35")
    t8 = " Nina has 6 x 8 = 46 tulips.\nThe rabbits eat 13 so 46 - 13 = 31.\n#### 31"
    ha = b2.hit_attribution(t8, p8)
    assert [(h["value"], h["step"]["step_no"], h["step"]["status"]) for h in ha] == [
        ("48", 1, "slip"), ("35", 2, "slip")]
    # example 9: a coincidental hit that the certificate counts
    p9 = prob("Mia has 20 stickers. She gives 4 stickers to each of her 3 friends. "
              "How many stickers does she have left?",
              "She gives away 4*3=<<4*3=12>>12 stickers.\nShe has 20-12=<<20-12=8>>8 stickers left.", "8")
    t9 = " Mia has 4 stickers and gets 4 more, 4 + 4 = 8.\nShe has 20 + 8 = 28 stickers.\n#### 28"
    assert [h["value"] for h in b2.hit_attribution(t9, p9)] == ["8"] and not c.certify(t9, p9).E


def test_exclusion_parsers():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "s.txt")
        open(p, "w", encoding="utf-8").write(
            "\n######## /x/g32_texts/delphi-6e20-2.9Bparams-29.9Btokens.jsonl\n"
            "===== 100 i3201 none hits 0/3 V*['70'] gold 175 neq 2 nok 1\nY: text\n"
            "######## /x/o16_texts/delphi-1e22-9.7Bparams-160Btokens-seed62746.jsonl\n"
            "===== 7 i115 ref hits 1/1 V*['3'] gold 3 neq 1 nok 1\nPOOL x\nTOTAL 2\n")
        assert bx.parse_sample_dump(p) == [("G32", "6e20", "orig", "100", 3201),
                                           ("O16", "1e22", "62746", "7", 115)]
        q = os.path.join(d, "c.jsonl")
        rows = [("delphi-1e21-3.4Bparams-46.3Btokens.jsonl", "0", 0),
                ("delphi-9e19-1.4Bparams-10.6Btokens.jsonl", "3", 7),
                ("delphi-1e21-3.4Bparams-46.3Btokens-seed42.jsonl", "5", 170),
                ("delphi-1e21-3.4Bparams-46.3Btokens.jsonl", "5", 171),
                ("delphi-6e20-2.9Bparams-29.9Btokens.jsonl", "9", 300),
                ("delphi-1e21-3.4Bparams-46.3Btokens-seed42.jsonl", "5", 85)]
        with open(q, "w") as f:
            for fn, pid, i in rows:
                f.write(json.dumps({"file": fn, "pid": pid, "i": i, "old": [], "new": []}) + "\n")
        got = bx.parse_changed(q)
        assert [g[0] for g in got] == ["O_b", "O_b", "G32", "G32", "G32", "O16"]
        assert got[2] == ("G32", "1e21", "42", "5", 170) and got[5] == ("O16", "1e21", "42", "5", 85)


# ---- hit gate and certificate decision (PREREG 4.2; added 2026-11-28) ----------------------------

PASS_SPEC = [("floor", 0, "unsup", "unsup", "否", "", 25), ("large", 0, "ref", "ref", "是", "是", 25)]
ONLY_MISS_SPEC = [("floor", 0, "unsup", "unsup", "否", "", 25),
                  ("large", 0, "ref", "ref", "是", "是", 22), ("large", 0, "unsup", "alt", "是", "", 3)]
FALSE_FAIL_SPEC = ONLY_MISS_SPEC + [("floor", 0, "alt", "alt", "否", "", 3)]
HITS_OK = [(["1", "2", "3", "4", "5"], ["是", "是", "是", "是", "不确定"])]      # 4/5 = 0.80 passes
HITS_BAD = [(["1", "2", "3", "4", "5"], ["是", "是", "是", "否", "不确定"])]     # 3/5 = 0.60 fails


def test_hit_gate_counts_unsure_as_not_genuine():
    key, labels = synth(PASS_SPEC, hits=HITS_OK)
    h = sa.score(key, labels, boot_b=200)["hits"]
    assert h["gate_precision"]["k"] == 4 and h["gate_precision"]["n"] == 5
    assert h["gate"] == "passed" and h["precision"]["rate"] == 1.0
    key, labels = synth(PASS_SPEC, hits=HITS_BAD)
    h = sa.score(key, labels, boot_b=200)["hits"]
    assert h["gate"] == "failed" and abs(h["gate_precision"]["rate"] - 0.6) < 1e-12


def test_hit_gate_incomplete_keeps_decision_pending():
    key, labels = synth(PASS_SPEC, hits=[(["1", "2"], ["是", ""])])
    r = sa.score(key, labels, boot_b=200)
    assert r["hits"]["gate"] == "incomplete" and r["decision"]["status"] == "pending"


def test_certificate_decision_rules():
    def dec(spec, hits):
        key, labels = synth(spec, hits=hits)
        return sa.score(key, labels, boot_b=200)["decision"]["certificate"]
    assert dec(PASS_SPEC, HITS_OK) == "default"
    assert dec(PASS_SPEC, HITS_BAD) == "fail"
    assert dec(ONLY_MISS_SPEC, HITS_OK) == "implicit"
    assert dec(ONLY_MISS_SPEC, HITS_BAD) == "fail"
    assert dec(FALSE_FAIL_SPEC, HITS_OK) == "fail"


# ---- blinding stream and rate suppression (added 2026-11-28) -------------------------------------

def _identity(key):
    """Which samples are drawn / reserved and where, without any id."""
    out = [(sec, _key_tuple(r), r.get("rank_in_stratum"), r.get("batch"), r["sample_text_sha256"])
           for sec in ("correct", "hits") for r in key[sec].values()]
    batches = sorted((bt["stratum"], bt["batch"], tuple(sorted(_key_tuple(key["correct"][i]) for i in bt["ids"])))
                     for bt in key["extension_batches"].values())
    reserve = {n: [x[:6] for x in key["reserve_order"][n]] for n in ("floor", "large", "hits")}
    return sorted(out), batches, reserve


def _content(items):
    return collections.Counter(
        json.dumps([it["kind"], it["question"], it["reference_solution"], it["reference_intermediates"],
                    it["sample_text"], it.get("hit_values")], ensure_ascii=False) for it in items)


def _labeller_files(root, key):
    return [os.path.join(root, "audit_v2_items.json"), os.path.join(root, "audit_v2_labels_template.json"),
            os.path.join(root, "page", "audit_v2_page_data.json")] + [
        os.path.join(root, bt["file"]) for bt in key["extension_batches"].values()]


def test_blind_seed_is_only_in_the_key():
    key, _ = _built()
    seed = key["_meta"]["blind_seed"]
    assert isinstance(seed, int) and not isinstance(seed, bool) and 0 <= seed < 2 ** 128
    assert seed != b2.SEED and seed.bit_length() > 64
    assert "blind_seed" in open(KEY_PATH, encoding="utf-8").read()
    for p in _labeller_files(A2, key) + [EXCL_PATH, os.path.join(A2, "SHA256SUMS"),
                                         os.path.join(A2, "build_audit_v2.py"),
                                         os.path.join(A2, "score_audit_v2.py"),
                                         os.path.join(A2, "guideline_zh.md"),
                                         os.path.join(A2, "page", "index.html"), os.path.abspath(__file__)]:
        blob = open(p, encoding="utf-8").read()
        assert str(seed) not in blob and ("%x" % seed) not in blob.lower(), os.path.basename(p)
    # the scorer hands on the public seed only
    assert "blind" not in open(os.path.join(A2, "score_audit_v2.py"), encoding="utf-8").read()


def test_public_stream_replay_reproduces_no_id():
    """The attack of the pre-publication check: replay random.Random(SEED) with the three published
    eligible counts (exclusions.json), then draw the ids, the two block shuffles and the batch codes
    as the old builder did. With the blind stream none of them comes out."""
    key, items = _built()
    eff = json.load(open(EXCL_PATH, encoding="utf-8"))["_meta"]["effect_on_eligible"]
    sizes = [eff[n]["remaining"] for n in ("correct_floor", "correct_large", "hits_floor")]
    cnt = key["_meta"]["counts"]
    assert sizes == [cnt["floor"]["eligible"], cnt["large"]["eligible"], cnt["hits"]["eligible"]]
    assert sizes == [len(key["reserve_order"][n]) for n in ("floor", "large", "hits")]
    rng = random.Random(b2.SEED)
    orders = []
    for n in sizes:
        o = list(range(n))
        rng.shuffle(o)
        orders.append(o)
    # the selection itself is public and replayable (this is what must stay unchanged): the shuffle
    # of the canonical order gives the stored reserve order
    idx = bx.load_index(os.path.join(A2, "pool", "index.csv.gz"))
    excluded = bx.load_excluded(EXCL_PATH, idx)
    el = sorted((k for k, r in idx.items() if r["E"] == "1" and int(r["k"]) > 0 and k[1] in b2.FLOOR
                 and k not in excluded), key=b2.canon)
    assert [el[j] for j in orders[0]] == [(x[0], x[1], x[2], x[3], int(x[4])) for x in key["reserve_order"]["floor"]]
    n_acc = {n: sum(1 for x in key["reserve_order"][n] if x[5] == "in") for n in ("floor", "large", "hits")}
    assert n_acc["hits"] == 100 and n_acc["floor"] + n_acc["large"] == len(key["correct"])
    old = set(i for i in json.load(open(os.path.join(A1, "audit_key.json"), encoding="utf-8"))
              if not i.startswith("_"))
    taken = set(old)
    replay_ids = b2.make_ids(sum(n_acc.values()), rng, 8, taken)
    real_ids = list(key["correct"]) + list(key["hits"])
    assert len(replay_ids) == len(real_ids) == 640
    assert not (set(replay_ids) & set(real_ids))
    # the old builder went on: shuffle 250, shuffle 100, batch codes
    a, h = list(range(250)), list(range(100))
    rng.shuffle(a)
    rng.shuffle(h)
    n_batches = len(key["extension_batches"])
    replay_codes = b2.make_ids(n_batches, rng, 6, taken)
    assert not (set(replay_codes) & set(key["extension_batches"]))
    assert not (set("ext_%s.json" % x for x in replay_codes) & set(os.listdir(os.path.join(A2, "reserve"))))
    # the replayed gate order is not the file order either: position of each item in the file vs.
    # the position the public stream would have given it (accepted order: floor, then large)
    byrank = {s: [i for _, i in sorted((r["rank_in_stratum"], i) for i, r in key["correct"].items()
                                       if r["stratum"] == s and r["batch"] == 0)] for s in ("floor", "large")}
    base = byrank["floor"] + byrank["large"]
    assert [base[j] for j in a] != [it["id"] for it in items[:250]]
    hit_acc = [x[6] for x in key["reserve_order"]["hits"] if x[5] == "in"]
    assert [hit_acc[j] for j in h] != [it["id"] for it in items[250:]]
    # no other use of the public stream gives ids: ids drawn directly from Random(SEED) do not match
    assert not (set(b2.make_ids(640, random.Random(b2.SEED), 8, set(old))) & set(real_ids))


def test_new_blind_seed_changes_ids_and_order_not_samples():
    key, items = _built()
    with tempfile.TemporaryDirectory() as d:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):            # no key in d: a new blind seed is generated
            assert b2.main(["--out", d]) == 0
        k2 = json.load(open(os.path.join(d, "audit_v2_key.json"), encoding="utf-8"))
        it2 = json.load(open(os.path.join(d, "audit_v2_items.json"), encoding="utf-8"))
        s1, s2 = key["_meta"]["blind_seed"], k2["_meta"]["blind_seed"]
        assert s1 != s2 and 0 <= s2 < 2 ** 128
        assert str(s2) not in buf.getvalue() and str(s1) not in buf.getvalue()
        for p in _labeller_files(d, k2):
            assert str(s2) not in open(p, encoding="utf-8").read()
        # the same samples are drawn and reserved, at the same ranks and in the same batches
        assert _identity(key) == _identity(k2)
        assert k2["_meta"]["counts"] == key["_meta"]["counts"] and k2["_meta"]["seed"] == b2.SEED
        assert _content(items) == _content(it2)
        ext1 = [it for bt in key["extension_batches"].values()
                for it in json.load(open(os.path.join(A2, bt["file"]), encoding="utf-8"))["items"]]
        ext2 = [it for bt in k2["extension_batches"].values()
                for it in json.load(open(os.path.join(d, bt["file"]), encoding="utf-8"))["items"]]
        assert _content(ext1) == _content(ext2) and len(ext2) == len(key["correct"]) - 250
        # every id, every batch code and the shown orders are different
        ids1 = set(key["correct"]) | set(key["hits"])
        ids2 = set(k2["correct"]) | set(k2["hits"])
        assert len(ids2) == 640 and not (ids1 & ids2)
        assert not (set(key["extension_batches"]) & set(k2["extension_batches"]))
        assert all(len(i) == 8 and set(i) <= set(b2.ID_ALPHABET) for i in ids2)
        assert [it["sample_text"] for it in items[:250]] != [it["sample_text"] for it in it2[:250]]
        assert [it["sample_text"] for it in items[250:]] != [it["sample_text"] for it in it2[250:]]
        assert [it["kind"] for it in it2] == ["correct"] * 250 + ["hits"] * 100
        # --new-blind-seed replaces the seed although a key exists; stale batch files are removed
        with contextlib.redirect_stdout(io.StringIO()):
            assert b2.main(["--out", d, "--new-blind-seed"]) == 0
        k3 = json.load(open(os.path.join(d, "audit_v2_key.json"), encoding="utf-8"))
        assert k3["_meta"]["blind_seed"] not in (s1, s2) and _identity(k3) == _identity(key)
        assert sorted(os.listdir(os.path.join(d, "reserve"))) == sorted(
            "ext_%s.json" % x for x in k3["extension_batches"])
        assert not (set(k3["extension_batches"]) & set(k2["extension_batches"]))


_RATE_WORDS = ("miss", "false", "precision", "DECISION", "kappa", "wilson", "bootstrap", "passed", "failed")
_RATE_KEYS = {"rate", "wilson95", "miss", "false", "precision", "gate_precision", "criteria", "passed",
              "kappa", "channel_by_human", "route_agreement", "bootstrap95_item_cluster",
              "mean_item_precision", "n_yes", "n_no", "groups"}


def _keys_of(o):
    if isinstance(o, dict):
        return set(o) | set().union(*[_keys_of(v) for v in o.values()]) if o else set()
    if isinstance(o, list):
        return set().union(*[_keys_of(v) for v in o]) if o else set()
    return set()


def _run_cli(key, labels):
    with tempfile.TemporaryDirectory() as d:
        kp, lp, jp = (os.path.join(d, n) for n in ("key.json", "labels.json", "out.json"))
        json.dump(key, open(kp, "w"), ensure_ascii=False)
        json.dump(labels, open(lp, "w"), ensure_ascii=False)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = sa.main(["--labels", lp, "--key", kp, "--json", jp])
        return rc, buf.getvalue(), json.load(open(jp, encoding="utf-8"))


def _assert_no_rate(rc, out, js):
    assert rc == 3
    body = "\n".join(out.splitlines()[2:])               # after the two sha256 lines
    for w in _RATE_WORDS:
        assert w not in body, w
    assert not re.search(r"\d\.\d\d", body) and "/" not in body.replace("reserve/ext_", "")
    assert "pending" in body
    assert not (_keys_of(js) & _RATE_KEYS), sorted(_keys_of(js) & _RATE_KEYS)
    assert js["decision"] == {"status": "pending", "certificate": None}
    assert js["correct"]["variants"] == {} and js["correct"]["rates"] == "withheld" == js["hits"]["rates"]


def test_no_rate_before_the_final_complete_label_file():
    # (a) correct set complete, ONE hit value unlabelled: nothing of the correct set is shown either
    key, labels = synth(BASE, hits=[(["1", "2"], ["是", "否"]), (["3", "4"], ["是", ""])])
    full = sa.score(key, labels, boot_b=50, partial=True)
    assert full["correct"]["status"] == "complete" and full["correct"]["variants"]["default"]["groups"]
    rc, out, js = _run_cli(key, labels)
    _assert_no_rate(rc, out, js)
    assert js["correct"]["status"] == "complete" and js["correct"]["label_counts"] == {"yes": 53, "no": 45, "unsure": 2}
    assert (js["hits"]["n_values"], js["hits"]["n_labelled_values"], js["hits"]["n_unlabelled_values"]) == (4, 3, 1)
    assert js["hits"]["gate"] == "incomplete" and "labelled 3, unlabelled 1" in out
    assert "是 53, 否 45, 不确定 2; unlabelled 0" in out
    assert sa.score(key, labels, boot_b=50) == {k: js[k] for k in ("correct", "hits", "decision")}
    # (b) hit set complete, one required correct label missing: the hit verdict is withheld too
    key, labels = synth(BASE, hits=HITS_BAD)
    del labels["c0000"]
    rc, out, js = _run_cli(key, labels)
    _assert_no_rate(rc, out, js)
    assert js["correct"]["status"] == "incomplete" and js["correct"]["n_missing"] == 1
    assert js["correct"]["label_counts"] == {"yes": 52, "no": 45, "unsure": 2}
    assert js["hits"]["complete"] is True and js["hits"]["gate"] == "pending"
    # (c) everything in the gate set and the hit set labelled, but the rule calls for a reserve batch
    key, labels = synth(_ext_spec(12, [(6, False)]), hits=HITS_OK)
    rc, out, js = _run_cli(key, labels)
    _assert_no_rate(rc, out, js)
    assert js["correct"]["status"] == "extension_pending" and "reserve/ext_f1.json (25 items, 25 unlabelled)" in out
    assert js["correct"]["label_counts"] == {"yes": 30, "no": 12, "unsure": 5}
    # (d) the called batch labelled only in part: still nothing
    part = [i for i, r in key["correct"].items() if r["batch"] == 1][:24]
    for i in part:
        labels[i] = {"genuine": "否", "same_route": "", "note": ""}
    rc, out, js = _run_cli(key, labels)
    _assert_no_rate(rc, out, js)
    assert js["correct"]["extension"]["pending"][0]["n_unlabelled"] == 1
    # (e) the final, complete file: rates and the decision are printed, exit 0
    key, labels = synth(_ext_spec(12, [(9, True)]), hits=HITS_OK)
    rc, out, js = _run_cli(key, labels)
    assert rc == 0 and "CERTIFICATE DECISION: default" in out and "gate precision" in out
    assert js["correct"]["variants"]["default"]["groups"]["pooled"]["false"]["n"] == 21
    # the real key with the empty template and with only the correct block filled in
    rkey, items = _built()
    tmpl = json.load(open(TMPL_PATH, encoding="utf-8"))
    rc, out, js = _run_cli(rkey, tmpl)
    _assert_no_rate(rc, out, js)
    for it in items[:250]:
        ch = rkey["correct"][it["id"]]["certificate"]["channel"]
        tmpl[it["id"]]["genuine"] = "是" if ch in ("ref", "alt") else "否"
    rc, out, js = _run_cli(rkey, tmpl)
    _assert_no_rate(rc, out, js)
    assert js["correct"]["status"] == "complete" and js["hits"]["n_labelled_values"] == 0
    assert str(rkey["_meta"]["blind_seed"]) not in out and "blind_seed" not in json.dumps(js)


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok  ", name)
            except Exception as e:                   # noqa: BLE001
                fails += 1
                print("FAIL", name, repr(e)[:300])
    sys.exit(1 if fails else 0)
