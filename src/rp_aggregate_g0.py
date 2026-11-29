#!/usr/bin/env python3
"""rp_aggregate_g0.py -- aggregation that writes the two input files of the G0 decision script
(prereg/g0_analysis_spec.md section 2) from readout, NLL and RL-evaluation shards.

Reads only shards with a completion marker (PREREG 11 "Output isolation"): per (stream, set) every
job directory is scanned, the data file is checked against the marker's sha256, and samples are
de-duplicated by (unit, sample_index) (a duplicate must carry the same seed). A stream must be
complete (every unit, every sample index) unless --allow-incomplete, which drops the incomplete
stream and reports it.

Stream discipline (ops/v11/R2_SPEC.md item 6, decisions D-R1..D-R4). Per stream the manifest reports
the set of code sha256, engine blocks, shard budgets and backends of its markers; more than one of
any of them is an error. A shard finished by several jobs is an error unless the stream's engine
mode is "bi" and the copies are byte-identical (D-R4; an NLL stream of the registered hf backend
has no bi mode, so its duplicates are always an error); the kept copy is the one with the earliest
marker time, and the event is reported as a cross-engine audit. Across streams: one NLL backend and
NLL engine block over all bases and sets; one shard token budget and one engine block over all
sample streams (so also over the sets of one (run, step)). Every counted sample shard must come
from an engine with a passing canary record for its model in
<out-root>/canary/<model fingerprint>.jsonl:
  - a "pass" decision on its pre-canary that is not canary-only, was taken by >= 2 engines on
    pairwise different GPU UUIDs, and does not rest on a revoked reference;
  - no failing post-canary of that engine;
  - for each of its counted shards, the passing post-canary the shard's marker names
    (canary.post_seq: drawn after the shard's samples, before its files were written).
A shard whose post-canary record is missing from the registry is an error, unless the engine is
named with --accept-missing-post-canary '<engine id>=<reason>' (repeatable; one engine per use,
never a blanket switch; listed in the manifest with its reason; a name that matches no engine with
a missing record is an error).
Normal-mode streams (the D-R5 fallback only; ops/v11/P_SPEC.md D-P1): canaries are record-only, so
no "pass" record exists and none is asked for. Such a stream needs, per engine, a "record_only"
decision in mode normal (not canary-only, >= 2 engines on different GPU UUIDs, no failed decision)
and the recorded post-canary of every counted shard; the identity counts (pre: engine vs engine and
vs the reference; post: vs the engine's own pre-canary) are REPORTED in the manifest under
canary.normal_mode, with no threshold. The manifest says that this protection is weaker than in bi
mode. A bi stream is never accepted on a "record_only" record, nor a normal stream on a "pass".

It refuses to compute certificate readouts unless --certificate-decision-file names an existing
JSON file {"decision": "default" | "implicit", ...}: PREREG 4.2 forbids certificate readouts on
main-protocol samples before the certificate decision is recorded. "implicit" runs the
pre-specified `implicit = True` variant; "fail" (or anything else) is refused. A path containing
/eng/ and markers of engineering or synthetic runs are refused. Sealed bases (1e22, 1e23) are
refused unless --sealed-unblinded-file exists.

Inputs
    <out-root>/readout/<base label>/{sym_instances,sym_originals,gsm8k_test,p3}/<job>/shard_*.{jsonl.gz,done}
    <out-root>/nll/<base label>/{sym_instances,gsm8k_test}/<job>/...
    <out-root>/eval/<run>/step_<SSS>/{sym_instances,sym_originals[,gsm8k_test]}/<job>/...
    run = <base label>__lr<tag>__s<rl_seed>; only runs with lr tag --lr-tag (default x1) are read.

Outputs (in --out-dir)
    base_readouts.csv   one row per (base, template), the 98 templates with a k > 0 instance:
        base, template, n_sym, x_sym, n_inst, x_pass8, x_der, x_unsup, G, n_orig, x_orig, G_orig,
        x_der_orig, x_unsup_orig, nll_ms, eq_rate, G_null
        + extra columns the decision script ignores: x_ref, parse_share, n_eq, n_ok, n_loc,
          bpb_ref, n_nll_inst, k_orig
    rl_evals.csv        one row per (base, rl_seed, step, template):
        base, rl_seed, step, template, n_sym, x_sym, n_orig, x_orig, sampler_seed
        + extra: run, G, x_der, x_unsup, eq_rate, parse_share
    checkpoint_readouts.csv   pooled readouts per checkpoint (base readout, each RL save) and set:
        kind, base, run, rl_seed, step, set, subset, n_units, n, x, acc, pass_at_n, G, p_ref,
        p_der, p_unsup, exec, exec_local, eq_rate, parse_share, G_null, nll_ms, bpb_ref
    gsm8k_problem_readouts.csv.gz   the same per (checkpoint, GSM8K test problem with k > 0)
    aggregate_manifest.json   inputs (every shard's sha256), counts, duplicates, code sha256

CLI
    python3 -I rp_aggregate_g0.py --out-root <runs root> --prompts-dir <s0/prompts>
        --milestones <s0/symbolic/gsm_symbolic_milestones.jsonl>
        --gsm8k-milestones <s0/milestones/gsm8k_test_milestones.jsonl> --gnull-dir <s0/gnull>
        --certificate-decision-file <json> --out-dir <dir>
        [--bases id=label,...] [--lr-tag x1] [--steps 0,20,40,60] [--workers 8]
        [--allow-incomplete] [--no-gsm8k] [--sealed-unblinded-file <file>]
        [--accept-missing-post-canary '<engine id>=<reason>' ...]
    Exit codes: 0 written; 2 input or protocol error; 3 certificate decision missing or not usable.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import multiprocessing
import os
import re
import signal
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rp_cert as C          # noqa: E402  (frozen, read-only)
import rp_gnull as GN        # noqa: E402
import rp_readout as R       # noqa: E402

AGG_VERSION = "rp-aggregate-g0-1.2"
# g0_analysis_spec.md section 2 (identical to rp_g0_analyze.BASE_CKPT; checked by the tests)
G0_BASES = {
    "1e21_orig": "delphi-1e21-3.4Bparams-46.3Btokens",
    "1e21_seed42": "delphi-1e21-3.4Bparams-46.3Btokens-seed42",
    "1e21_seed62746": "delphi-1e21-3.4Bparams-46.3Btokens-seed62746",
    "C_small": "delphi-3e20-1.4Bparams-35.2Btokens",
    "C_large": "delphi-3e20-3.4Bparams-13.9Btokens",
}
TEMPLATES_EXCLUDED = (85, 87)
REGISTERED_TEMPLATES = tuple(t for t in range(100) if t not in TEMPLATES_EXCLUDED)
_SEALED = re.compile(r"delphi-1e2[23]-")
BASE_COLS = ["base", "template", "n_sym", "x_sym", "n_inst", "x_pass8", "x_der", "x_unsup", "G",
             "n_orig", "x_orig", "G_orig", "x_der_orig", "x_unsup_orig", "nll_ms", "eq_rate",
             "G_null", "x_ref", "parse_share", "n_eq", "n_ok", "n_loc", "bpb_ref", "n_nll_inst",
             "k_orig"]
RL_COLS = ["base", "rl_seed", "step", "template", "n_sym", "x_sym", "n_orig", "x_orig",
           "sampler_seed", "run", "G", "x_der", "x_unsup", "eq_rate", "parse_share"]
CKPT_COLS = ["kind", "base", "run", "rl_seed", "step", "set", "subset", "n_units", "n", "x", "acc",
             "pass_at_n", "G", "p_ref", "p_der", "p_unsup", "exec", "exec_local", "eq_rate",
             "parse_share", "G_null", "nll_ms", "bpb_ref"]
PROB_COLS = ["kind", "base", "run", "rl_seed", "step", "set", "unit_id", "index", "k", "n", "x",
             "G", "x_ref", "x_der", "x_unsup", "n_eq", "n_ok", "n_loc", "n_eq_samples",
             "n_parsed_samples", "G_null", "nll_ms", "bpb_ref"]


class DecisionError(RuntimeError):
    pass


# ----------------------------------------------------------------------------------------------
# Certificate decision
# ----------------------------------------------------------------------------------------------

def read_decision(path: Optional[str], synthetic_test: bool = False) -> dict:
    """{"implicit": bool, "decision": str, "sha256": str | None}. Raises DecisionError."""
    if synthetic_test:
        return {"implicit": False, "decision": "synthetic-test", "sha256": None}
    if not path:
        raise DecisionError("--certificate-decision-file is required: no certificate readout is "
                            "computed before the certificate decision is recorded (PREREG 4.2)")
    if not os.path.isfile(path):
        raise DecisionError("certificate decision file not found: %s" % path)
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        dec = d["decision"]
    except (ValueError, KeyError, TypeError) as e:
        raise DecisionError("certificate decision file is not a JSON object with a 'decision' "
                            "key: %r" % (e,))
    if dec not in ("default", "implicit"):
        raise DecisionError("certificate decision is %r: only 'default' or 'implicit' license "
                            "certificate readouts with rp-cert-1.1" % (dec,))
    cert_sha = R.sha256_file(os.path.abspath(C.__file__))
    if d.get("cert_sha256") not in (None, cert_sha):
        raise DecisionError("the decision file names another certificate (%s, here %s)"
                            % (d.get("cert_sha256"), cert_sha))
    return {"implicit": dec == "implicit", "decision": dec, "sha256": R.sha256_file(path)}


# ----------------------------------------------------------------------------------------------
# Shards -> samples
# ----------------------------------------------------------------------------------------------

def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def marker_time(mk: dict) -> float:
    """Time a shard was finished: the marker's time_end (epoch), else its node_clock_end, else
    the marker file's mtime."""
    t = mk.get("time_end")
    if isinstance(t, (int, float)) and not isinstance(t, bool):
        return float(t)
    try:
        return time.mktime(time.strptime(mk.get("node_clock_end", "")[:19], "%Y-%m-%dT%H:%M:%S"))
    except (ValueError, TypeError):
        pass
    k = mk.get("shard")
    try:
        return os.path.getmtime(os.path.join(mk["_job_dir"], R.shard_names(int(k))[1]))
    except (OSError, TypeError, ValueError):
        return float("inf")


def load_stream(sdir: str, synthetic_test: bool = False) -> Tuple[List[dict], dict]:
    """All records of one (stream, set) directory from marked shards, de-duplicated.
    Returns (records, info). Raises ProtocolError when the markers of the directory disagree in
    plan, protocol, model, code sha256, engine block, budget or backend, and on a duplicated
    shard that is not a byte-identical copy in a stream whose mode allows one."""
    if "/eng/" in (os.path.abspath(sdir) + "/") and not synthetic_test:
        raise R.ProtocolError("engineering output is never aggregated: %s" % sdir)
    done = R.scan_done(sdir)
    info = {"dir": sdir, "shards": 0, "shards_duplicated": 0, "samples": 0,
            "samples_duplicated": 0, "files": [], "protocol": None, "plan_id": None,
            "model_fingerprint": None, "kind": None, "code_sha256_set": [], "engine_set": [],
            "budget_set": [], "backend_set": [], "engine_mode": None, "duplicates": [],
            "engines": {}, "engine_post_seqs": {}, "markers_without_canary": 0}
    recs: List[dict] = []
    seen: Dict[Tuple[str, int], int] = {}
    ident = None
    codes, engines, budgets, backends = {}, {}, {}, {}
    for k in sorted(done):
        for mk in done[k]:
            cur = (mk.get("plan_id"), mk.get("protocol_sha256"), mk.get("model_fingerprint"))
            if ident is None:
                ident = cur
                info.update(plan_id=cur[0], model_fingerprint=cur[2], protocol=mk.get("protocol"))
            elif cur != ident:
                raise R.ProtocolError("%s mixes plans, protocols or models" % sdir)
            if bool(mk.get("synthetic")) != bool(synthetic_test):
                raise R.ProtocolError("%s: synthetic marker / --synthetic-test mismatch"
                                      % mk["_job_dir"])
            if mk.get("engineering") and not synthetic_test:
                raise R.ProtocolError("%s holds engineering shards" % mk["_job_dir"])
            proto = mk.get("protocol") or {}
            is_nll = "nll_version" in proto
            eng = proto.get("engine")
            if not isinstance(eng, dict):
                raise R.ProtocolError("%s: a marker carries no engine block (written before the "
                                      "R2 readout code)" % mk["_job_dir"])
            codes[_canon(mk.get("code_sha256"))] = mk.get("code_sha256")
            engines[_canon(eng)] = eng
            bud = mk.get("units_per_shard") if is_nll else proto.get("shard_token_budget")
            budgets[_canon(bud)] = bud
            bk = proto.get("backend") if is_nll else ("fake" if eng.get("fake") else "vllm")
            backends[_canon(bk)] = bk
            info["kind"] = "nll" if is_nll else "sample"
            info["engine_mode"] = eng.get("engine_mode")
    info["code_sha256_set"] = [codes[c] for c in sorted(codes)]
    info["engine_set"] = [engines[c] for c in sorted(engines)]
    info["budget_set"] = [budgets[c] for c in sorted(budgets)]
    info["backend_set"] = [backends[c] for c in sorted(backends)]
    for what, got in (("code sha256", codes), ("engine blocks", engines),
                      ("shard budgets", budgets), ("backends", backends)):
        if len(got) > 1:
            raise R.ProtocolError("%s: its markers carry %d different %s (a stream has one): %s"
                                  % (sdir, len(got), what, " | ".join(sorted(got))[:600]))
    # D-R4, to the letter (review finding P3): byte-identical duplicates only in bi mode. The
    # hf NLL engine block has no engine_mode, so a duplicated NLL shard is an error.
    dup_ok = info["engine_mode"] == "bi"
    for k in sorted(done):
        mks = sorted(done[k], key=lambda m: (marker_time(m), m["_job_dir"]))
        mk = mks[0]                          # the earliest marker, not the first directory name
        info["shards"] += 1
        sha = R.sha256_file(mk["_data"])
        if sha != mk.get("sha256"):
            raise R.ProtocolError("%s: sha256 differs from its marker" % mk["_data"])
        if len(mks) > 1:
            info["shards_duplicated"] += len(mks) - 1
            others = []
            for o in mks[1:]:
                osha = R.sha256_file(o["_data"])
                if osha != o.get("sha256"):
                    raise R.ProtocolError("%s: sha256 differs from its marker" % o["_data"])
                others.append([os.path.relpath(o["_data"], sdir), osha])
            same = all(o[1] == sha for o in others)
            if not (dup_ok and same):
                why = "the copies differ" if not same else \
                    "duplicates are accepted only in a batch-invariant (bi) stream"
                raise R.ProtocolError(
                    "%s: shard %d was finished by %d jobs (%s) and %s; a stream has one writer "
                    "(D-R4)" % (sdir, k, len(mks),
                                ", ".join(os.path.basename(m["_job_dir"]) for m in mks), why))
            info["duplicates"].append({"shard": k, "kept": os.path.relpath(mk["_data"], sdir),
                                       "byte_identical_copies": others})
        info["files"].append([os.path.relpath(mk["_data"], sdir), sha])
        can = mk.get("canary") if isinstance(mk.get("canary"), dict) else {}
        eid = can.get("engine_id") if can.get("used") else None
        if eid is None:
            info["markers_without_canary"] += 1
        else:
            info["engines"][eid] = info["engines"].get(eid, 0) + 1
            info["engine_post_seqs"].setdefault(eid, []).append(can.get("post_seq"))
        rows = R.read_gz_jsonl(mk["_data"])
        if len(rows) != mk.get("n_records"):
            raise R.ProtocolError("%s: record count differs from its marker" % mk["_data"])
        for r in rows:
            key = (r["unit_id"], r.get("sample_index", 0))
            if key in seen:
                if r.get("seed") != seen[key]:
                    raise R.ProtocolError("%s: (%s, %s) appears twice with different seeds"
                                          % (sdir, key[0], key[1]))
                info["samples_duplicated"] += 1
                continue
            seen[key] = r.get("seed")
            recs.append(r)
    info["samples"] = len(recs)
    return recs, info


def parse_accept_missing(items: Optional[Sequence[str]]) -> Dict[str, str]:
    """--accept-missing-post-canary '<engine id>=<reason>' -> {engine id: reason}."""
    out: Dict[str, str] = {}
    for it in items or ():
        eid, sep, reason = str(it).partition("=")
        if not sep or not eid.strip() or not reason.strip():
            raise R.ProtocolError("--accept-missing-post-canary takes '<engine id>=<reason>', one "
                                  "engine per use; got %r" % (it,))
        if eid.strip() in out:
            raise R.ProtocolError("--accept-missing-post-canary names %s twice" % eid.strip())
        out[eid.strip()] = reason.strip()
    return out


def check_canaries(out_root: str, streams: Dict[str, dict],
                   accept_missing_post: Optional[Dict[str, str]] = None) -> dict:
    """Every counted shard of every sample stream comes from an engine with a passing canary
    record for its model (D-R2):
      - a "pass" decision that lists the engine, is not canary-only, was taken by >= 2 engines
        on pairwise different GPU UUIDs and does not rest on a revoked reference, and no
        failing decision that lists it;
      - no failing post-canary of the engine;
      - for each counted shard, a passing post-canary with the seq its marker names.
    `accept_missing_post` {engine id: reason} lifts the last condition for the named engines
    only (review finding C2: the switch used to be global); a name that matches no engine with
    a missing record is an error. Returns the summary kept in the manifest; raises
    ProtocolError otherwise."""
    accept = dict(accept_missing_post or {})
    summary = {"checked": True, "engines": 0, "shards": 0, "post_missing": [],
               "registries": {}, "revoked_references": [], "normal_mode": None}
    normal = {"streams": [], "engines": {},
              "gate": "record-only (ops/v11/P_SPEC.md D-P1): the counts below are reported, no "
                      "threshold was applied and no shard was refused for a count",
              "protection": "weaker than bi mode: integrity rests on the weight check, the GPU "
                            "identity / health records and this aggregator's checks",
              "n_requests_per_canary": R.CANARY_UNITS * R.CANARY_PER_UNIT}
    cache: Dict[str, List[dict]] = {}
    engines_seen = set()
    used_accept = set()
    for tag in sorted(streams):
        info = streams[tag]
        if info.get("kind") != "sample":
            continue
        if info.get("markers_without_canary"):
            raise R.ProtocolError("%s: %d counted shards carry no canary record"
                                  % (info["dir"], info["markers_without_canary"]))
        fp = info["model_fingerprint"]
        path = R.registry_path(out_root, fp)
        if path not in cache:
            cache[path] = R.registry_read(path)
            rel = os.path.relpath(path, out_root)
            summary["registries"][rel] = R.sha256_file(path) if os.path.isfile(path) else None
            for rid, rv in sorted(R.registry_revoked(cache[path]).items()):
                summary["revoked_references"].append(
                    {"registry": rel, "reference_rid": rid, "reason": rv.get("reason"),
                     "time": rv.get("time"), "reference_job": rv.get("reference_job")})
        recs = cache[path]
        revoked = R.registry_revoked(recs)
        mode = info.get("engine_mode")
        if mode not in R.CANARY_GATE:
            raise R.ProtocolError("%s: engine mode %r has no canary rule" % (info["dir"], mode))
        # bi: exact identity, recorded as "pass". normal: record-only, recorded as "record_only"
        want = "pass" if R.CANARY_GATE[mode] == "exact" else "record_only"
        if mode == "normal":
            normal["streams"].append(tag)
        for eid, n in sorted(info["engines"].items()):
            decs = [r for r in recs if r.get("kind") == "decision" and eid in (r.get("engines") or [])]

            def paired(r):
                flat = [u for g in (r.get("gpu_uuids") or []) for u in (g or [None])]
                return (int(r.get("n_engines") or 0) >= 2 and len(flat) >= 2 and all(flat)
                        and len(set(flat)) == len(flat))
            good = [r for r in decs if r.get("result") == want and r.get("mode") == mode
                    and not r.get("canary_only") and paired(r)]
            if not good or any(r.get("result") != want or r.get("mode") != mode for r in decs):
                raise R.ProtocolError("%s: engine %s (%d shards) has no %s pre-canary "
                                      "decision (engine mode %s) of >= 2 engines on different "
                                      "GPUs in %s, or a decision with another result or mode"
                                      % (info["dir"], eid, n,
                                         "passing" if want == "pass" else "record-only",
                                         mode, path))
            bad_ref = sorted({str(r.get("reference_rid")) for r in good
                              if r.get("reference_rid") in revoked})
            if bad_ref:
                raise R.ProtocolError("%s: engine %s (%d shards) was checked against a canary "
                                      "reference that has been revoked (%s); its shards must not "
                                      "be counted" % (info["dir"], eid, n, ", ".join(bad_ref)))
            posts = [r for r in recs if r.get("kind") == "engine" and r.get("phase") == "post"
                     and r.get("engine_id") == eid]
            if any(r.get("status") != want for r in posts):
                raise R.ProtocolError("%s: engine %s has a failing post-canary (a post-canary "
                                      "whose status is not %r: failed, or written under another "
                                      "rule); its shards must not be counted"
                                      % (info["dir"], eid, want))
            have = {r.get("seq") for r in posts if r.get("seq") is not None}
            seqs = info.get("engine_post_seqs", {}).get(eid) or [None] * n
            missing = [s for s in seqs if s is None or s not in have]
            if missing:
                if eid not in accept:
                    raise R.ProtocolError(
                        "%s: engine %s: %d of its %d counted shards have no post-canary record "
                        "in %s (seq %s); redraw the shards, or name this engine with "
                        "--accept-missing-post-canary '%s=<reason>'"
                        % (info["dir"], eid, len(missing), n, path,
                           ",".join(str(s) for s in sorted(missing, key=str)), eid))
                used_accept.add(eid)
                summary["post_missing"].append({"stream": tag, "engine": eid, "shards": n,
                                                "shards_without_post_canary": len(missing),
                                                "reason": accept[eid]})
            if mode == "normal":
                # D-P1: the counts are the report; nothing above compared them with a threshold
                ent = normal["engines"].setdefault(eid, {"streams": [], "shards": 0})
                ent["streams"].append(tag)
                ent["shards"] += n
                ent["pre_vs_partner_identical"] = sorted(
                    p.get("identical") for r in good for p in (r.get("pairwise") or [])
                    if eid in (p.get("a"), p.get("b")))
                ent["pre_vs_reference_identical"] = sorted(
                    p.get("identical") for r in good for p in (r.get("vs_reference") or [])
                    if p.get("engine") == eid)
                counts = [r.get("identical_to_pre") for r in posts
                          if isinstance(r.get("identical_to_pre"), int)]
                ent["post_vs_own_pre_identical"] = {
                    "n": len(counts), "min": min(counts) if counts else None,
                    "max": max(counts) if counts else None}
            engines_seen.add(eid)
            summary["shards"] += n
    unused = sorted(set(accept) - used_accept)
    if unused:
        raise R.ProtocolError("--accept-missing-post-canary names engine(s) that have no counted "
                              "shard with a missing post-canary record: %s" % ", ".join(unused))
    summary["engines"] = len(engines_seen)
    if normal["streams"]:
        allc = [c for e in normal["engines"].values()
                for c in (e["pre_vs_partner_identical"] + e["pre_vs_reference_identical"]
                          + [e["post_vs_own_pre_identical"]["min"],
                             e["post_vs_own_pre_identical"]["max"]]) if isinstance(c, int)]
        normal["identical_min_over_all_comparisons"] = min(allc) if allc else None
        normal["identical_max_over_all_comparisons"] = max(allc) if allc else None
        summary["normal_mode"] = normal
    return summary


def check_consistency(streams: Dict[str, dict]) -> dict:
    """Cross-stream assertions of R2 item 6. Returns the summary kept in the manifest."""
    def distinct(tags, key):
        out = {}
        for t in tags:
            for v in streams[t].get(key) or []:
                out.setdefault(_canon(v), []).append(t)
        return out
    nll = sorted(t for t in streams if streams[t].get("kind") == "nll")
    smp = sorted(t for t in streams if streams[t].get("kind") == "sample")
    res = {}
    for name, tags, key, what in (
            ("nll_backend", nll, "backend_set", "NLL backends (one backend for all bases and sets)"),
            ("nll_engine", nll, "engine_set", "NLL engine blocks (backend, batch, versions, GPU)"),
            ("shard_token_budget", smp, "budget_set",
             "shard token budgets (one for the sets of a (run, step) and for all G0 streams)"),
            ("sample_engine", smp, "engine_set",
             "engine blocks of the sample streams (mode, settings, versions, GPU)")):
        got = distinct(tags, key)
        if len(got) > 1:
            raise R.ProtocolError("the streams carry %d different %s: %s"
                                  % (len(got), what, "; ".join(
                                      "%s in %s" % (c[:200], ",".join(ts[:3]) + ("..." if len(ts) > 3 else ""))
                                      for c, ts in sorted(got.items()))))
        res[name] = json.loads(next(iter(got))) if got else None
    # reported, not asserted: the number of units per NLL shard changes no value, and the code
    # version is one per stream (load_stream) but may differ between streams
    res["nll_units_per_shard"] = [json.loads(c) for c in sorted(distinct(nll, "budget_set"))]
    res["code_sha256"] = [json.loads(c) for c in sorted(distinct(sorted(streams), "code_sha256_set"))]
    res["duplicate_shards_byte_identical"] = sum(len(streams[t].get("duplicates") or [])
                                                 for t in streams)
    return res


def group_samples(recs: Sequence[dict], unit_ids: Sequence[str], n_samples: int, what: str
                  ) -> Dict[str, List[str]]:
    """{unit_id: [text of sample 0, ..., n-1]}; raises when the stream is not exactly complete."""
    by: Dict[str, Dict[int, str]] = {}
    for r in recs:
        by.setdefault(r["unit_id"], {})[int(r["sample_index"])] = r["text"]
    extra = sorted(set(by) - set(unit_ids))
    if extra:
        raise R.ProtocolError("%s: %d units outside the set (e.g. %s)" % (what, len(extra),
                                                                          extra[0]))
    out = {}
    missing = 0
    for u in unit_ids:
        d = by.get(u, {})
        if sorted(d) != list(range(n_samples)):
            missing += 1
            continue
        out[u] = [d[j] for j in range(n_samples)]
    if missing:
        raise IncompleteStream("%s: %d of %d units lack some of their %d samples"
                               % (what, missing, len(unit_ids), n_samples))
    return out


class IncompleteStream(R.ProtocolError):
    pass


# ----------------------------------------------------------------------------------------------
# Certification (multiprocessing)
# ----------------------------------------------------------------------------------------------

_W: dict = {}


def _init_worker(probs, foreign, implicit):
    _W["probs"], _W["foreign"], _W["implicit"] = probs, foreign, implicit


def certify_unit(task) -> dict:
    """(tag, problem set, unit_id, texts, with_null) -> counts of one (checkpoint, unit) cell."""
    tag, pset, uid, texts, with_null = task
    prob = _W["probs"][pset][uid]
    implicit = _W["implicit"]
    fps = _W["foreign"].get(pset, {}).get(uid) if with_null else None
    o = {"tag": tag, "unit_id": uid, "k": prob.k, "n": len(texts), "x": 0, "sum_g": 0.0,
         "x_ref": 0, "x_alt": 0, "x_der": 0, "x_unsup": 0, "n_eq": 0, "n_ok": 0, "n_loc": 0,
         "n_eq_samples": 0, "n_parsed_samples": 0, "sum_gnull": None}
    if fps is not None:
        o["sum_gnull"] = 0.0
    for y in texts:
        c = C.certify(y, prob, implicit=implicit)
        o["x"] += int(c.E)
        if c.g is not None:
            o["sum_g"] += c.g
        o["x_ref"] += int(c.channel == "ref")
        o["x_alt"] += int(c.channel == "alt")
        o["x_der"] += int(c.E and c.derived)
        o["x_unsup"] += int(c.channel == "unsup")
        o["n_eq"] += c.n_eq
        o["n_ok"] += c.n_ok
        o["n_loc"] += c.n_loc
        o["n_eq_samples"] += int(c.n_eq >= 1)
        o["n_parsed_samples"] += int(c.n_parsed >= 1)
        if fps is not None:
            o["sum_gnull"] += GN.g_null_sample(y, fps, implicit)
    return o


def run_certify(tasks: Sequence[tuple], probs, foreign, implicit: bool, workers: int
                ) -> Dict[Tuple[str, str], dict]:
    out = {}
    if workers <= 1:
        _init_worker(probs, foreign, implicit)
        for t in tasks:
            r = certify_unit(t)
            out[(r["tag"], r["unit_id"])] = r
        return out
    ctx = multiprocessing.get_context("fork")
    _init_worker(probs, foreign, implicit)       # inherited by the forked workers
    # Forked workers must die on SIGTERM without running Python code: a handler that raises (as
    # the samplers install) would unwind the parent's copied stack inside the child and run the
    # parent's cleanup code there. The default action is restored for the lifetime of the pool.
    old = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:
        with ctx.Pool(workers) as pool:
            for r in pool.imap_unordered(certify_unit, tasks, chunksize=8):
                out[(r["tag"], r["unit_id"])] = r
    finally:
        signal.signal(signal.SIGTERM, old)
    return out


# ----------------------------------------------------------------------------------------------
# Pooling
# ----------------------------------------------------------------------------------------------

def _f(x) -> str:
    return "" if x is None else ("%.10g" % x)


def pool_cells(cells: Sequence[dict]) -> dict:
    """Pooled readouts over cells of k > 0 units (sum x / sum n)."""
    n = sum(c["n"] for c in cells)
    if n == 0:
        return {"n_units": 0, "n": 0}
    n_eq = sum(c["n_eq"] for c in cells)
    gn = [c["sum_gnull"] for c in cells]
    return {
        "n_units": len(cells), "n": n, "x": sum(c["x"] for c in cells),
        "acc": sum(c["x"] for c in cells) / n,
        "pass_at_n": sum(1 for c in cells if c["x"] > 0) / len(cells),
        "x_pass": sum(1 for c in cells if c["x"] > 0),
        "G": sum(c["sum_g"] for c in cells) / n,
        "x_ref": sum(c["x_ref"] for c in cells), "x_der": sum(c["x_der"] for c in cells),
        "x_unsup": sum(c["x_unsup"] for c in cells),
        "p_ref": sum(c["x_ref"] for c in cells) / n,
        "p_der": sum(c["x_der"] for c in cells) / n,
        "p_unsup": sum(c["x_unsup"] for c in cells) / n,
        "n_eq": n_eq, "n_ok": sum(c["n_ok"] for c in cells),
        "n_loc": sum(c["n_loc"] for c in cells),
        "exec": (sum(c["n_ok"] for c in cells) / n_eq) if n_eq else None,
        "exec_local": (sum(c["n_loc"] for c in cells) / n_eq) if n_eq else None,
        "eq_rate": sum(c["n_eq_samples"] for c in cells) / n,
        "parse_share": sum(c["n_parsed_samples"] for c in cells) / n,
        "G_null": (sum(gn) / n) if all(g is not None for g in gn) else None,
    }


def mean_or_none(xs: Sequence[Optional[float]]) -> Tuple[Optional[float], int]:
    v = [x for x in xs if x is not None]
    return ((sum(v) / len(v)) if v else None), len(v)


def write_csv(path: str, cols: Sequence[str], rows: Sequence[dict], gz: bool = False) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(cols), lineterminator="\n", extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({c: (_f(r.get(c)) if isinstance(r.get(c), float) or r.get(c) is None
                        else r.get(c)) for c in cols})
    data = buf.getvalue().encode("utf-8")
    if gz:
        b = io.BytesIO()
        with gzip.GzipFile(filename="", fileobj=b, mode="wb", mtime=0) as g:
            g.write(data)
        data = b.getvalue()
    R.write_bytes_atomic(path, data)
    return R.sha256_file(path)


# ----------------------------------------------------------------------------------------------
# Main aggregation
# ----------------------------------------------------------------------------------------------

def parse_bases(arg: Optional[str]) -> Dict[str, str]:
    if not arg:
        return dict(G0_BASES)
    out = {}
    for item in arg.split(","):
        bid, _, label = item.partition("=")
        if not bid or not label:
            raise SystemExit("--bases takes id=label pairs")
        out[bid] = R.check_label(label, "base label")
    if len(set(out.values())) != len(out):
        raise SystemExit("--bases: a label is used twice")
    return out


def discover_runs(out_root: str, label_to_id: Dict[str, str], lr_tag: str) -> List[dict]:
    d = os.path.join(out_root, "eval")
    runs = []
    if not os.path.isdir(d):
        return runs
    for run in sorted(os.listdir(d)):
        try:
            p = R.parse_run(run)
        except ValueError:
            continue
        if p["base"] not in label_to_id or p["lr_tag"] != lr_tag:
            continue
        steps = []
        for sd in sorted(os.listdir(os.path.join(d, run))):
            m = re.fullmatch(r"step_(\d{3})", sd)
            if m:
                steps.append(int(m.group(1)))
        runs.append({"run": run, "base": label_to_id[p["base"]], "label": p["base"],
                     "rl_seed": p["rl_seed"], "steps": steps})
    return runs


def aggregate(args) -> int:
    synth = bool(args.synthetic_test)
    decision = read_decision(args.certificate_decision_file, synth)
    if "/eng/" in (os.path.abspath(args.out_root) + "/") and not synth:
        raise R.ProtocolError("--out-root contains /eng/: engineering output is never aggregated")
    bases = parse_bases(args.bases)
    for bid, label in bases.items():
        if _SEALED.match(label) and not (args.sealed_unblinded_file
                                         and os.path.isfile(args.sealed_unblinded_file)):
            raise R.ProtocolError("%s is a sealed base (PREREG 4.2, 8): not certified before the "
                                  "E3 forecast hash is public" % label)
    label_to_id = {v: k for k, v in bases.items()}
    steps = [int(s) for s in args.steps.split(",") if s != ""]
    verify = not synth

    # ---- problems and foreign sets
    probs, rows, foreign = {}, {}, {}
    rows["sym_instances"], probs["sym_instances"] = GN.build_problems(
        "sym_instances", args.prompts_dir, args.milestones, verify_sha=verify)
    rows["sym_originals"], probs["sym_originals"] = GN.build_problems(
        "sym_originals", args.prompts_dir, verify_sha=verify)
    with_gsm8k = not args.no_gsm8k
    if with_gsm8k:
        rows["gsm8k_test"], probs["gsm8k_test"] = GN.build_problems(
            "gsm8k_test", args.prompts_dir, None, args.gsm8k_milestones, verify_sha=verify)
    gnull_sha = {}
    for s in ("sym_instances",) + (("gsm8k_test",) if with_gsm8k else ()):
        path = os.path.join(args.gnull_dir, GN.FILES[s])
        gnull_sha[GN.FILES[s]] = R.sha256_file(path)
        asg = GN.load_assignment(path, s)
        kpos = [u for u, p in probs[s].items() if p.k > 0]
        if sorted(asg) != sorted(kpos):
            raise R.ProtocolError("%s does not cover exactly the k > 0 units of %s" % (path, s))
        foreign[s] = {u: GN.foreign_problems(probs[s][u], asg[u]) for u in kpos}
    inst_by_t: Dict[int, List[str]] = {}
    for r in rows["sym_instances"]:
        if probs["sym_instances"][r["id"]].k > 0:
            inst_by_t.setdefault(int(r["template_id"]), []).append(r["id"])
    orig_by_t = {int(r["template_id"]): r["id"] for r in rows["sym_originals"]}
    templates = sorted(inst_by_t)
    if not synth and tuple(templates) != REGISTERED_TEMPLATES:
        raise R.ProtocolError("the templates with a k > 0 instance are not the 98 registered ones")
    kpos_gsm = [r["id"] for r in rows.get("gsm8k_test", []) if probs["gsm8k_test"][r["id"]].k > 0]
    index_of = {r["id"]: r["index"] for r in rows.get("gsm8k_test", [])}

    manifest = {"version": AGG_VERSION, "cert_version": C.CERT_VERSION, "decision": decision,
                "bases": bases, "lr_tag": args.lr_tag, "steps": steps, "streams": {},
                "dropped_incomplete": [], "gnull_sha256": gnull_sha, "synthetic_test": synth,
                "code_sha256": {os.path.basename(m.__file__): R.sha256_file(
                    os.path.abspath(m.__file__)) for m in (sys.modules[__name__], R, GN, C)}}

    # ---- load streams
    tasks: List[tuple] = []

    def add_stream(tag, key, set_name, n, pset, unit_ids, with_null, required=True):
        sdir = R.set_dir(args.out_root, key, set_name)
        if not os.path.isdir(sdir):
            if required:
                raise IncompleteStream("missing stream %s" % sdir)
            return False
        recs, info = load_stream(sdir, synth)
        if info["kind"] not in (None, "sample"):
            raise R.ProtocolError("%s does not hold sample shards" % sdir)
        groups = group_samples(recs, unit_ids, n, "%s/%s" % (key, set_name))
        proto = info["protocol"] or {}
        if proto.get("set") != set_name or proto.get("n_samples") != n:
            raise R.ProtocolError("%s: marker protocol does not match (%s, %d samples)"
                                  % (sdir, set_name, n))
        info["sampler_seed"] = proto.get("sampler_seed")
        info["temperature"] = proto.get("temperature")
        manifest["streams"][tag] = info
        for u in unit_ids:
            if pset == "sym_originals" or probs[pset][u].k > 0 or pset == "gsm8k_test":
                tasks.append((tag, pset, u, groups[u], with_null and probs[pset][u].k > 0))
        return True

    inst_ids = [r["id"] for r in rows["sym_instances"]]
    orig_ids = [r["id"] for r in rows["sym_originals"]]
    gsm_ids = [r["id"] for r in rows.get("gsm8k_test", [])]
    base_ok, evals = [], []
    for bid, label in bases.items():
        key = "readout/%s" % label
        try:
            add_stream("B|%s|sym_instances" % bid, key, "sym_instances", 8, "sym_instances",
                       inst_ids, True)
            add_stream("B|%s|sym_originals" % bid, key, "sym_originals", 256, "sym_originals",
                       orig_ids, False)
            if with_gsm8k:
                add_stream("B|%s|gsm8k_test" % bid, key, "gsm8k_test", 64, "gsm8k_test", gsm_ids,
                           True, required=False)
                add_stream("B|%s|p3" % bid, key, "p3", 64, "gsm8k_test", gsm_ids[:256], True,
                           required=False)
            base_ok.append(bid)
        except IncompleteStream as e:
            if not args.allow_incomplete:
                raise
            manifest["dropped_incomplete"].append(str(e))
            tasks[:] = [t for t in tasks if not t[0].startswith("B|%s|" % bid)]
    for run in discover_runs(args.out_root, label_to_id, args.lr_tag):
        for step in run["steps"]:
            if step not in steps:
                continue
            key = "eval/%s/step_%03d" % (run["run"], step)
            tag0 = "E|%s|%d|" % (run["run"], step)
            try:
                add_stream(tag0 + "sym_instances", key, "sym_instances", 8, "sym_instances",
                           inst_ids, False)
                add_stream(tag0 + "sym_originals", key, "sym_originals", 64, "sym_originals",
                           orig_ids, False)
                has_g = with_gsm8k and add_stream(tag0 + "gsm8k_test", key, "gsm8k_test", 64,
                                                  "gsm8k_test", gsm_ids, False, required=False)
                seed = str(R.eval_seed(run["run"], step))
                for s in ("sym_instances", "sym_originals"):
                    if manifest["streams"][tag0 + s]["sampler_seed"] != seed:
                        raise R.ProtocolError("%s: sampler seed differs from eval_seed" % key)
                evals.append(dict(run, step=step, tag=tag0, sampler_seed=seed, has_gsm8k=has_g))
            except IncompleteStream as e:
                if not args.allow_incomplete:
                    raise
                manifest["dropped_incomplete"].append(str(e))
                tasks[:] = [t for t in tasks if not t[0].startswith(tag0)]

    # ---- NLL
    nll: Dict[Tuple[str, str], Dict[str, dict]] = {}
    for bid in list(base_ok):
        try:
            for s in ("sym_instances",) + (("gsm8k_test",) if with_gsm8k else ()):
                sdir = R.set_dir(args.out_root, "nll/%s" % bases[bid], s)
                if not os.path.isdir(sdir):
                    if s == "sym_instances":
                        raise IncompleteStream("missing NLL stream %s" % sdir)
                    continue
                recs, info = load_stream(sdir, synth)
                if info["kind"] not in (None, "nll"):
                    raise R.ProtocolError("%s does not hold NLL shards" % sdir)
                d = {r["unit_id"]: r for r in recs}
                want = inst_ids if s == "sym_instances" else gsm_ids
                if sorted(d) != sorted(want):
                    raise IncompleteStream("%s: NLL units incomplete (%d of %d)"
                                           % (sdir, len(d), len(want)))
                manifest["streams"]["N|%s|%s" % (bid, s)] = info
                nll[(bid, s)] = d
        except IncompleteStream as e:
            if not args.allow_incomplete:
                raise
            manifest["dropped_incomplete"].append(str(e))
            base_ok.remove(bid)
            tasks[:] = [t for t in tasks if not t[0].startswith("B|%s|" % bid)]

    # ---- one model per checkpoint: the sample streams and the NLL streams of a base, and the
    # sets of one (run, step), must all carry the same model fingerprint in their markers
    def one_model(what, tags):
        fps = sorted({str(manifest["streams"][t]["model_fingerprint"]) for t in tags
                      if t in manifest["streams"]})
        if len(fps) > 1:
            raise R.ProtocolError("%s: its streams come from different models (%s)"
                                  % (what, ", ".join(fps)))
    for bid in base_ok:
        one_model("base %s" % bid, ["%s|%s|%s" % (kind, bid, s) for kind in ("B", "N")
                                    for s in R.SETS])
    for ev in evals:
        one_model("%s step %d" % (ev["run"], ev["step"]),
                  [ev["tag"] + s for s in ("sym_instances", "sym_originals", "gsm8k_test")])

    # ---- stream discipline: one backend, budget and engine block; passing canaries (R2 item 6)
    manifest["consistency"] = check_consistency(manifest["streams"])
    if not synth or args.synthetic_canary:
        manifest["canary"] = check_canaries(
            args.out_root, manifest["streams"],
            parse_accept_missing(args.accept_missing_post_canary))
    else:
        manifest["canary"] = {"checked": False, "why": "--synthetic-test without --synthetic-canary"}

    # ---- certify
    cells = run_certify(tasks, probs, foreign, decision["implicit"], args.workers)

    # ---- base_readouts.csv
    base_rows, ckpt_rows, prob_rows = [], [], []
    for bid in base_ok:
        tagI, tagO = "B|%s|sym_instances" % bid, "B|%s|sym_originals" % bid
        all_inst = []
        for t in templates:
            cs = [cells[(tagI, u)] for u in inst_by_t[t]]
            all_inst += cs
            p = pool_cells(cs)
            co = cells[(tagO, orig_by_t[t])]
            nm, n_nll = mean_or_none([nll[(bid, "sym_instances")][u]["nll_ms"]
                                      for u in inst_by_t[t]])
            if nm is None:
                raise R.ProtocolError("template %d has no instance with a math position" % t)
            bp, _ = mean_or_none([nll[(bid, "sym_instances")][u]["bpb_ref"]
                                  for u in inst_by_t[t]])
            if p["n"] != 8 * len(cs):
                raise R.ProtocolError("template %d: n_sym is not 8 per instance" % t)
            base_rows.append({
                "base": bid, "template": str(t), "n_sym": p["n"], "x_sym": p["x"],
                "n_inst": len(cs), "x_pass8": p["x_pass"], "x_der": p["x_der"],
                "x_unsup": p["x_unsup"], "G": p["G"], "n_orig": co["n"], "x_orig": co["x"],
                "G_orig": (co["sum_g"] / co["n"]) if co["k"] > 0 else None,
                "x_der_orig": co["x_der"], "x_unsup_orig": co["x_unsup"], "nll_ms": nm,
                "eq_rate": p["eq_rate"], "G_null": p["G_null"], "x_ref": p["x_ref"],
                "parse_share": p["parse_share"], "n_eq": p["n_eq"], "n_ok": p["n_ok"],
                "n_loc": p["n_loc"], "bpb_ref": bp, "n_nll_inst": n_nll, "k_orig": co["k"]})
        p = pool_cells(all_inst)
        nm, _ = mean_or_none([nll[(bid, "sym_instances")][c["unit_id"]]["nll_ms"]
                              for c in all_inst])
        bp, _ = mean_or_none([nll[(bid, "sym_instances")][c["unit_id"]]["bpb_ref"]
                              for c in all_inst])
        ckpt_rows.append(dict(p, kind="base", base=bid, run="", rl_seed="", step="",
                              set="sym_instances", subset="kpos_98_templates", nll_ms=nm,
                              bpb_ref=bp))
        for s in ("gsm8k_test", "p3"):
            tag = "B|%s|%s" % (bid, s)
            if tag not in manifest["streams"]:
                continue
            ids = [u for u in kpos_gsm if (tag, u) in cells]
            nd = nll.get((bid, "gsm8k_test"), {})
            for subset, sel in (("kpos", ids),
                                ("kpos_dev_index_lt_256", [u for u in ids if index_of[u] < 256]),
                                ("kpos_index_ge_256", [u for u in ids if index_of[u] >= 256])):
                if not sel:
                    continue
                p = pool_cells([cells[(tag, u)] for u in sel])
                nm, _ = mean_or_none([nd[u]["nll_ms"] for u in sel]) if nd else (None, 0)
                bp, _ = mean_or_none([nd[u]["bpb_ref"] for u in sel]) if nd else (None, 0)
                ckpt_rows.append(dict(p, kind="base", base=bid, run="", rl_seed="", step="",
                                      set=s, subset=subset, nll_ms=nm, bpb_ref=bp))
            allc = [cells[(tag, u)] for u in (gsm_ids if s == "gsm8k_test" else gsm_ids[:256])
                    if (tag, u) in cells]
            ckpt_rows.append({"kind": "base", "base": bid, "run": "", "rl_seed": "", "step": "",
                              "set": s, "subset": "all_incl_k0", "n_units": len(allc),
                              "n": sum(c["n"] for c in allc), "x": sum(c["x"] for c in allc),
                              "acc": sum(c["x"] for c in allc) / max(1, sum(c["n"] for c in allc)),
                              "pass_at_n": sum(1 for c in allc if c["x"] > 0) / max(1, len(allc))})
            for u in ids:
                c = cells[(tag, u)]
                prob_rows.append({
                    "kind": "base", "base": bid, "run": "", "rl_seed": "", "step": "", "set": s,
                    "unit_id": u, "index": index_of[u], "k": c["k"], "n": c["n"], "x": c["x"],
                    "G": c["sum_g"] / c["n"], "x_ref": c["x_ref"], "x_der": c["x_der"],
                    "x_unsup": c["x_unsup"], "n_eq": c["n_eq"], "n_ok": c["n_ok"],
                    "n_loc": c["n_loc"], "n_eq_samples": c["n_eq_samples"],
                    "n_parsed_samples": c["n_parsed_samples"],
                    "G_null": (c["sum_gnull"] / c["n"]) if c["sum_gnull"] is not None else None,
                    "nll_ms": nd[u]["nll_ms"] if nd else None,
                    "bpb_ref": nd[u]["bpb_ref"] if nd else None})

    # ---- rl_evals.csv
    rl_rows = []
    for ev in evals:
        tagI, tagO = ev["tag"] + "sym_instances", ev["tag"] + "sym_originals"
        all_inst = []
        for t in templates:
            cs = [cells[(tagI, u)] for u in inst_by_t[t]]
            all_inst += cs
            p = pool_cells(cs)
            co = cells[(tagO, orig_by_t[t])]
            rl_rows.append({"base": ev["base"], "rl_seed": ev["rl_seed"], "step": ev["step"],
                            "template": str(t), "n_sym": p["n"], "x_sym": p["x"],
                            "n_orig": co["n"], "x_orig": co["x"],
                            "sampler_seed": ev["sampler_seed"], "run": ev["run"], "G": p["G"],
                            "x_der": p["x_der"], "x_unsup": p["x_unsup"],
                            "eq_rate": p["eq_rate"], "parse_share": p["parse_share"]})
        ckpt_rows.append(dict(pool_cells(all_inst), kind="rl", base=ev["base"], run=ev["run"],
                              rl_seed=ev["rl_seed"], step=ev["step"], set="sym_instances",
                              subset="kpos_98_templates"))
        if ev["has_gsm8k"]:
            tag = ev["tag"] + "gsm8k_test"
            ckpt_rows.append(dict(pool_cells([cells[(tag, u)] for u in kpos_gsm]), kind="rl",
                                  base=ev["base"], run=ev["run"], rl_seed=ev["rl_seed"],
                                  step=ev["step"], set="gsm8k_test", subset="kpos"))
            for u in kpos_gsm:
                c = cells[(tag, u)]
                prob_rows.append({
                    "kind": "rl", "base": ev["base"], "run": ev["run"], "rl_seed": ev["rl_seed"],
                    "step": ev["step"], "set": "gsm8k_test", "unit_id": u, "index": index_of[u],
                    "k": c["k"], "n": c["n"], "x": c["x"], "G": c["sum_g"] / c["n"],
                    "x_ref": c["x_ref"], "x_der": c["x_der"], "x_unsup": c["x_unsup"],
                    "n_eq": c["n_eq"], "n_ok": c["n_ok"], "n_loc": c["n_loc"],
                    "n_eq_samples": c["n_eq_samples"],
                    "n_parsed_samples": c["n_parsed_samples"]})
    # independence of the sampler seeds inside a base (week1_engineering.yaml E9)
    by_base: Dict[str, List[str]] = {}
    for ev in evals:
        by_base.setdefault(ev["base"], []).append(ev["sampler_seed"])
    for bid, seeds in by_base.items():
        ro = [str(R.readout_sampler_seed(bases[bid], s)) for s in R.SETS]
        if len(set(seeds + ro)) != len(seeds) + len(ro):
            raise R.ProtocolError("sampler seeds of base %s are not pairwise different" % bid)

    os.makedirs(args.out_dir, exist_ok=True)
    manifest["outputs"] = {
        "base_readouts.csv": write_csv(os.path.join(args.out_dir, "base_readouts.csv"),
                                       BASE_COLS, base_rows),
        "rl_evals.csv": write_csv(os.path.join(args.out_dir, "rl_evals.csv"), RL_COLS, rl_rows),
        "checkpoint_readouts.csv": write_csv(os.path.join(args.out_dir,
                                                          "checkpoint_readouts.csv"),
                                             CKPT_COLS, ckpt_rows),
        "gsm8k_problem_readouts.csv.gz": write_csv(
            os.path.join(args.out_dir, "gsm8k_problem_readouts.csv.gz"), PROB_COLS, prob_rows,
            gz=True)}
    manifest["counts"] = {"base_rows": len(base_rows), "rl_rows": len(rl_rows),
                          "bases": len(base_ok), "evaluations": len(evals),
                          "templates": len(templates), "cells_certified": len(cells)}
    R.write_json_atomic(os.path.join(args.out_dir, "aggregate_manifest.json"), manifest)
    print(json.dumps({"status": "OK", "counts": manifest["counts"],
                      "dropped_incomplete": len(manifest["dropped_incomplete"]),
                      "outputs": manifest["outputs"]}, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="G0 input aggregation (certificate readouts)")
    ap.add_argument("--out-root", required=True, help="root holding readout/, nll/, eval/")
    ap.add_argument("--prompts-dir", required=True)
    ap.add_argument("--milestones", required=True)
    ap.add_argument("--gsm8k-milestones", default=None)
    ap.add_argument("--gnull-dir", required=True)
    ap.add_argument("--certificate-decision-file", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--bases", default=None, help="id=label,... (default: the 5 G0 bases)")
    ap.add_argument("--lr-tag", default="x1")
    ap.add_argument("--steps", default="0,20,40,60")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--allow-incomplete", action="store_true")
    ap.add_argument("--no-gsm8k", action="store_true",
                    help="skip the GSM8K test / P3 streams (the two G0 files do not need them)")
    ap.add_argument("--sealed-unblinded-file", default=None)
    ap.add_argument("--accept-missing-post-canary", action="append", default=[],
                    metavar="ENGINE_ID=REASON",
                    help="count the shards of THIS engine although the post-canary record of "
                    "some of them is missing from the registry; repeatable, one engine per use; "
                    "listed in the manifest with the reason")
    ap.add_argument("--synthetic-canary", action="store_true",
                    help="TEST ONLY, with --synthetic-test: also require the canary records")
    ap.add_argument("--synthetic-test", action="store_true",
                    help="TEST ONLY: accepts only shards whose markers say synthetic = true and "
                    "skips the certificate-decision requirement")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return aggregate(args)
    except DecisionError as e:
        print(json.dumps({"status": "REFUSED", "error": str(e)}))
        return 3
    except (R.ProtocolError, OSError, KeyError) as e:
        print(json.dumps({"status": "ERROR", "error": "%s: %s" % (type(e).__name__, e)}))
        return 2


if __name__ == "__main__":
    sys.exit(main())
