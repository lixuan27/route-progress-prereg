#!/usr/bin/env python3
"""RouteProgress S0: 5-shot GSM8K prompt prefixes, Marin `gsm8k` (5-shot harness variant) procedure.

Procedure (marin-community/marin @ b5c189df, lib/taskcompendium/.../importers/evaluation_harness.py
`compile_generation_documents`, fewshot.py `sample_indices`, FEWSHOT_SEED = 1234; it pins
lm-eval v0.4.12 / 6d642546 behaviour):

    random = Random(1234)                       # ONE stream for the whole split, source order
    for doc in eval_split:                      # every source ordinal advances the stream
        idx = random.sample(range(len(pool)), 5)          # pool = GSM8K train (7,473), source order
        prefix = "".join(f"Question: {pool[j].question}\nAnswer: {pool[j].answer}\n\n" for j in idx)
        prompt = prefix + f"Question: {doc.question}\nAnswer:"

`answer` is the raw GSM8K answer field (calculator annotations <<e=v>> kept, final line
"#### a"), so a block is "Question: q\nAnswer: w\n#### a\n\n". The first 256 test prefixes
reproduce P3's `metadata.exemplar_prefix` byte for byte (checked by `--verify-p3`).

Extensions that the upstream procedure does not define (frozen in the preregistration):
  * train split: same stream construction (fresh Random(1234), train source order) with the
    harness's exclude-current rule (`sample_indices(..., excluded_document=doc)`: draw 6, drop
    the problem itself, keep the first 5).
  * GSM-Symbolic: template t inherits the test prefix of its original problem (GSM8K test index
    `original_id`); the original and all 50 instances share it.

Standard library only (runs on the Mac's python 3.9 and on the cluster).
"""
import argparse
import hashlib
import json
import os
import sys
from random import Random
from typing import Dict, List, Optional, Sequence

FEWSHOT_SEED = 1234
SHOTS = 5
ANSWER_SEP = "\n#### "


def read_jsonl(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str, rows: Sequence[dict]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sample_indices(random: Random, pool: Sequence[dict], shots: int,
                   excluded_document: Optional[dict]) -> List[int]:
    """Verbatim logic of Marin's taskcompendium.importers.fewshot.sample_indices."""
    exclude = excluded_document is not None and shots > 0
    indices = random.sample(range(len(pool)), shots + int(exclude))
    if exclude:
        return [i for i in indices if pool[i] != excluded_document][:shots]
    return indices


def block(doc: dict) -> str:
    return f"Question: {doc['question']}\nAnswer: {doc['answer']}\n\n"


def build_prefix(pool: Sequence[dict], indices: Sequence[int]) -> str:
    return "".join(block(pool[j]) for j in indices)


def make_prompt(prefix: str, question: str) -> str:
    return f"{prefix}Question: {question}\nAnswer:"


def split_answer(answer: str):
    """GSM8K answer field -> (working incl. annotations, raw answer line, normalised gold)."""
    assert answer.count("#### ") == 1, answer[-80:]
    working, line = answer.rsplit("#### ", 1)
    line = line.strip()
    gold = line.replace(",", "").replace("$", "").strip()
    return working.rstrip("\n"), line, gold


def stream_indices(docs: Sequence[dict], pool: Sequence[dict], exclude_current: bool,
                   seed: int = FEWSHOT_SEED, shots: int = SHOTS) -> List[List[int]]:
    random = Random(seed)
    return [sample_indices(random, pool, shots, d if exclude_current else None) for d in docs]


def gsm8k_rows(split: str, docs: Sequence[dict], pool: Sequence[dict],
               exclude_current: bool) -> List[dict]:
    rows = []
    for i, (d, idx) in enumerate(zip(docs, stream_indices(docs, pool, exclude_current))):
        assert len(idx) == SHOTS and len(set(idx)) == SHOTS
        prefix = build_prefix(pool, idx)
        working, line, gold = split_answer(d["answer"])
        rows.append({
            "id": f"gsm8k-{split}-{i}", "split": split, "index": i,
            "question": d["question"], "gold": gold, "answer_line": line, "reference": working,
            "fewshot_indices": idx, "prefix_sha256": sha256_text(prefix),
            "prefix": prefix, "prompt": make_prompt(prefix, d["question"]),
        })
    return rows


def symbolic_rows(sym: Sequence[dict], test_rows: Sequence[dict]):
    """(instances, originals). Each template inherits its original test problem's prefix."""
    inst, orig, seen = [], [], set()
    for r in sym:
        t, k, o = int(r["id"]), int(r["instance"]), int(r["original_id"])
        base = test_rows[o]
        assert base["question"] == r["original_question"], (t, o)
        working, line, gold = split_answer(r["answer"])
        inst.append({
            "id": f"gsmsym-{t:03d}-{k:02d}", "template_id": t, "instance": k,
            "gsm8k_test_index": o,
            "question": r["question"], "gold": gold, "answer_line": line, "reference": working,
            "fewshot_indices": base["fewshot_indices"], "prefix_sha256": base["prefix_sha256"],
            "prefix": base["prefix"], "prompt": make_prompt(base["prefix"], r["question"]),
        })
        if t not in seen:
            seen.add(t)
            orig.append(dict(base, id=f"gsmsym-{t:03d}-orig", template_id=t, gsm8k_test_index=o,
                             gsm8k_id=base["id"]))
    return inst, orig


def check_no_leak(rows: Sequence[dict], pool: Sequence[dict], own_pool_index: bool,
                  forbidden: Optional[Dict[int, set]] = None) -> None:
    """No exemplar is the problem itself, and (GSM-Symbolic) none is the template's original."""
    for r in rows:
        ex_q = {pool[j]["question"] for j in r["fewshot_indices"]}
        assert r["question"] not in ex_q, r["id"]
        if own_pool_index:
            assert r["index"] not in r["fewshot_indices"], r["id"]
        if forbidden is not None:
            assert not (ex_q & forbidden[r["template_id"]]), r["id"]
        assert r["prompt"] == make_prompt(r["prefix"], r["question"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dir with gsm8k_test.jsonl, gsm8k_train.jsonl, "
                                                  "gsm_symbolic_main.jsonl, gsm8k_delphi.jsonl")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    test = read_jsonl(os.path.join(args.data, "gsm8k_test.jsonl"))
    train = read_jsonl(os.path.join(args.data, "gsm8k_train.jsonl"))
    sym = read_jsonl(os.path.join(args.data, "gsm_symbolic_main.jsonl"))
    p3 = read_jsonl(os.path.join(args.data, "gsm8k_delphi.jsonl"))
    assert len(test) == 1319 and len(train) == 7473 and len(sym) == 5000 and len(p3) == 256
    os.makedirs(args.out, exist_ok=True)

    test_rows = gsm8k_rows("test", test, train, exclude_current=False)
    n_ok = sum(r["prefix"] == p["metadata"]["exemplar_prefix"] and r["question"] == p["question"]
               and r["gold"] == p["answer"] and r["answer_line"] == p["metadata"]["answer_line"]
               for r, p in zip(test_rows, p3))
    print(f"P3 byte-exact prefix+question+answer match: {n_ok}/256")
    assert n_ok == 256
    train_rows = gsm8k_rows("train", train, train, exclude_current=True)
    inst, orig = symbolic_rows(sym, test_rows)
    assert len(inst) == 5000 and len(orig) == 100

    check_no_leak(test_rows, train, own_pool_index=False)
    check_no_leak(train_rows, train, own_pool_index=True)
    forb: Dict[int, set] = {}
    for r in inst:
        forb.setdefault(r["template_id"], set()).add(r["question"])
    for r in orig:
        forb[r["template_id"]].add(r["question"])
    check_no_leak(inst, train, own_pool_index=False, forbidden=forb)
    check_no_leak(orig, train, own_pool_index=False, forbidden=forb)
    by_t: Dict[int, set] = {}
    for r in inst + orig:
        by_t.setdefault(r["template_id"], set()).add(r["prefix_sha256"])
    assert all(len(v) == 1 for v in by_t.values()) and len(by_t) == 100

    files = {
        "gsm8k_test_prompts.jsonl": test_rows,
        "gsm8k_train_prompts.jsonl": train_rows,
        "gsm_symbolic_prompts.jsonl": inst,
        "gsm_symbolic_originals_prompts.jsonl": orig,
    }
    manifest = {"procedure": "marin gsm8k 5-shot harness (lm-eval v0.4.12 semantics)",
                "fewshot_seed": FEWSHOT_SEED, "shots": SHOTS, "p3_match": n_ok, "files": {}}
    sums = []
    for name, rows in files.items():
        path = os.path.join(args.out, name)
        write_jsonl(path, rows)
        digest = sha256_file(path)
        sums.append(f"{digest}  {name}")
        h = hashlib.sha256()
        for r in rows:
            h.update(r["prompt"].encode("utf-8") + b"\x00")
        manifest["files"][name] = {
            "rows": len(rows), "sha256": digest, "prompts_sha256": h.hexdigest(),
            "distinct_prefixes": len({r["prefix_sha256"] for r in rows}),
        }
        print(name, len(rows), digest)
    mpath = os.path.join(args.out, "prompts_manifest.json")
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
        f.write("\n")
    sums.append(f"{sha256_file(mpath)}  prompts_manifest.json")
    with open(os.path.join(args.out, "SHA256SUMS"), "w") as f:
        f.write("\n".join(sums) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
