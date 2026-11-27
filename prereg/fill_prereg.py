#!/usr/bin/env python3
"""Fill the {{...}} placeholders of PREREG_v1.0.md from the current files and write
PREREG_v1.0.filled.md. Run from routeprog/: /usr/bin/python3 prereg/fill_prereg.py
At freeze, the filled file is the one hashed into FREEZE_SHA256SUMS. Exit 1 if any placeholder
is left unfilled (missing file or value), so a frozen file can never contain one.
"""
import hashlib
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "prereg", "PREREG_v1.0.md")
DST = os.path.join(ROOT, "prereg", "PREREG_v1.0.filled.md")

HASHED = {
    "CERT_SPEC_SHA": "prereg/cert_spec.md",
    "CERT_SHA": "src/rp_cert.py",
    "G0_SPEC_SHA": "prereg/g0_analysis_spec.md",
    "G0_SCRIPT_SHA": "src/rp_g0_analyze.py",
    "TREND_SHA": "src/rp_trend.py",
    "PREFIX_SHA": "s0/prompts/SHA256SUMS",
    "RECIPE_SHA": "s0/rl_recipe/SHA256SUMS",
    "LOSS_SHA": "s0/loss/loss_table.csv",
    "GUIDELINE2_SHA": "s0/audit_v2/guideline_zh.md",
    "AUDIT2_ITEMS_SHA": "s0/audit_v2/audit_v2_items.json",
    "AUDIT2_KEY_SHA": "s0/audit_v2/audit_v2_key.json",
    "SCORE2_SHA": "s0/audit_v2/score_audit_v2.py",
}

# Literal values decided in S0; edit here, never in the filled file.
LITERAL = {
    "VERL_VERSION": "0.9.1",
    "SIM_SECTION": "6.3",  # section of the K+ simulation tables in g0_analysis_spec.md
    "LOSS_SOURCE": None,  # unused since the 20:39 revision; kept for the 20:16 draft
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def loss_source():
    prov = os.path.join(ROOT, "s0", "loss", "loss_table_provenance.json")
    if not os.path.exists(prov):
        return None
    import json
    d = json.load(open(prov))
    key = d.get("metric_key") or d.get("metric", {}).get("key")
    if not key:
        return None
    return ("(metric `%s`, final value, from the public Delphi table and the runs' public W&B "
            "summaries; `s0/loss/loss_table.csv`, sha256 {{LOSS_SHA}})" % key)


def main():
    text = open(SRC, encoding="utf-8").read()
    values = dict(LITERAL)
    if values.get("LOSS_SOURCE") is None:
        values["LOSS_SOURCE"] = loss_source()
    for k, rel in HASHED.items():
        p = os.path.join(ROOT, rel)
        values[k] = sha256(p) if os.path.exists(p) else None
    for _ in range(2):  # LOSS_SOURCE contains {{LOSS_SHA}}
        for k, v in values.items():
            if v is not None:
                text = text.replace("{{%s}}" % k, v)
    left = sorted(set(re.findall(r"\{\{([A-Z0-9_]+)\}\}", text)))
    open(DST, "w", encoding="utf-8").write(text)
    for k in sorted(values):
        print("%-16s %s" % (k, values[k] if values[k] is not None else "MISSING"))
    if left:
        print("UNFILLED:", ", ".join(left))
        return 1
    print("all placeholders filled ->", os.path.relpath(DST, ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
