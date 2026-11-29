"""Tests for src/rp_cert_decision.py and its contract with src/rp_aggregate_g0.read_decision.
Standard library + pytest; synthetic scorer results only (no audit label or key rate is read)."""
import hashlib
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import rp_cert_decision as D  # noqa: E402
import rp_aggregate_g0 as A  # noqa: E402

CERT_SHA = D.sha256_file(D.CERT)


def scored(tmp_path, labels_bytes=b'{"x": 1}\n', status="decided", certificate="default",
           cert_sha=CERT_SHA, labels_sha=None):
    lab = tmp_path / "labels.json"
    lab.write_bytes(labels_bytes)
    res = {"decision": {"status": status, "certificate": certificate},
           "labels_sha256": labels_sha or hashlib.sha256(labels_bytes).hexdigest(),
           "key_meta": {"cert_version": "rp-cert-1.1", "cert_sha256": cert_sha,
                        "items_sha256": "0" * 64, "seed": 1}}
    p = tmp_path / "scored.json"
    p.write_text(json.dumps(res), encoding="utf-8")
    return str(p), str(lab)


@pytest.mark.parametrize("cert", ["default", "implicit"])
def test_decided_result_is_accepted_by_the_aggregator(tmp_path, cert):
    s, lab = scored(tmp_path, certificate=cert)
    out = str(tmp_path / "certificate_decision.json")
    assert D.main(["--scored", s, "--labels", lab, "--out", out]) == 0
    d = json.load(open(out))
    assert d["decision"] == cert and d["cert_sha256"] == CERT_SHA
    r = A.read_decision(out)
    assert r["decision"] == cert and r["implicit"] == (cert == "implicit")


def test_fail_is_recorded_and_refused_by_the_aggregator(tmp_path):
    s, lab = scored(tmp_path, certificate="fail")
    out = str(tmp_path / "certificate_decision.json")
    assert D.main(["--scored", s, "--labels", lab, "--out", out]) == 0
    with pytest.raises(A.DecisionError):
        A.read_decision(out)


def test_raw_scorer_output_is_refused_by_the_aggregator(tmp_path):
    s, _ = scored(tmp_path)
    with pytest.raises(A.DecisionError):
        A.read_decision(s)          # nested {"decision": {...}} must never license readouts


@pytest.mark.parametrize("kw", [dict(status="pending", certificate=None),
                                dict(certificate="maybe"),
                                dict(cert_sha="f" * 64),
                                dict(labels_sha="e" * 64)])
def test_refusals(tmp_path, kw):
    s, lab = scored(tmp_path, **kw)
    out = tmp_path / "certificate_decision.json"
    assert D.main(["--scored", s, "--labels", lab, "--out", str(out)]) == 2
    assert not out.exists()


def test_never_overwrites_a_different_decision(tmp_path):
    s, lab = scored(tmp_path, certificate="default")
    out = str(tmp_path / "certificate_decision.json")
    assert D.main(["--scored", s, "--labels", lab, "--out", out]) == 0
    before = open(out, "rb").read()
    assert D.main(["--scored", s, "--labels", lab, "--out", out]) == 0   # identical rerun
    s2, lab2 = scored(tmp_path, certificate="implicit")
    assert D.main(["--scored", s2, "--labels", lab2, "--out", out]) == 2
    assert open(out, "rb").read() == before
