#!/usr/bin/env python3
"""rp_cert_decision.py -- turn the audit scorer's JSON result into the certificate-decision file
that src/rp_aggregate_g0.py requires (PREREG 4.2: no certificate readout on a main-protocol sample
before the decision is recorded).

    /usr/bin/python3 -I src/rp_cert_decision.py --scored <score_audit_v2.py --json output> \
        --labels <the scored label file> --out s0/audit_v2/certificate_decision.json

The file is written only from a decided result, never by hand:
  {"decision": "default" | "implicit" | "fail",
   "cert_version": ..., "cert_sha256": <sha256 of src/rp_cert.py, checked against the key>,
   "labels_sha256": ..., "scored_json_sha256": ..., "scorer_sha256": ..., "key_items_sha256": ...}
A "fail" decision is written too (it records the outcome), and the aggregator refuses it.
Exit codes: 0 written; 2 refused (pending result, hash mismatch, unknown decision, existing
different output).
"""
import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CERT = os.path.join(ROOT, "src", "rp_cert.py")
SCORER = os.path.join(ROOT, "s0", "audit_v2", "score_audit_v2.py")
DECISIONS = ("default", "implicit", "fail")


class Refused(RuntimeError):
    pass


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(scored_path, labels_path, cert_path=CERT, scorer_path=SCORER):
    with open(scored_path, encoding="utf-8") as f:
        res = json.load(f)
    dec = res.get("decision")
    if not isinstance(dec, dict) or dec.get("status") != "decided":
        raise Refused("the scored result is not decided (status %r): score a complete label file"
                      % (dec.get("status") if isinstance(dec, dict) else dec,))
    cert = dec.get("certificate")
    if cert not in DECISIONS:
        raise Refused("unknown certificate decision %r" % (cert,))
    lab_sha = sha256_file(labels_path)
    if res.get("labels_sha256") != lab_sha:
        raise Refused("the scored result names labels %s, the given label file is %s"
                      % (res.get("labels_sha256"), lab_sha))
    meta = res.get("key_meta") or {}
    cert_sha = sha256_file(cert_path)
    if meta.get("cert_sha256") != cert_sha:
        raise Refused("the audit key was built for certificate %s, src/rp_cert.py is %s"
                      % (meta.get("cert_sha256"), cert_sha))
    return {
        "decision": cert,
        "cert_version": meta.get("cert_version"),
        "cert_sha256": cert_sha,
        "labels_sha256": lab_sha,
        "scored_json_sha256": sha256_file(scored_path),
        "scorer_sha256": sha256_file(scorer_path),
        "key_items_sha256": meta.get("items_sha256"),
    }


def write(obj, out):
    text = json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True) + "\n"
    if os.path.exists(out):
        with open(out, encoding="utf-8") as f:
            if f.read() == text:
                return "identical"
        raise Refused("%s exists with different content; it is never overwritten" % out)
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, out)
    return "written"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scored", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        obj = build(a.scored, a.labels)
        state = write(obj, a.out)
    except (Refused, OSError, ValueError) as e:
        print("REFUSED: %s" % e, file=sys.stderr)
        return 2
    print("%s %s decision=%s sha256=%s" % (state, a.out, obj["decision"], sha256_file(a.out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
