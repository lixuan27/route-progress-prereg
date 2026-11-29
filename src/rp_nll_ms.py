#!/usr/bin/env python3
"""rp_nll_ms.py -- teacher-forced pass for NLL_ms and BPB_ref (PREREG v1.0 section 4.3; dense
control K+ of g0_analysis_spec 2.1, column `nll_ms`). No sampling is involved.

No vllm / torch / tokenizers import at module level.

Sequence of one unit
    ids = [BOS] + encode(prompt) + encode(completion), both encoded without special tokens and
    separately, so the prompt ids are exactly those of the reading sampler (PREREG 3.3).
    completion = " " + solution + "\\n#### " + answer_line   (the exemplars' own format; no EOS)
      gsm8k_test     solution = the gold solution with its <<e=v>> annotations
                     (`reference` of s0/prompts/gsm8k_test_prompts.jsonl; reference + answer line
                     equals the GSM8K `answer` field for all 1,319 problems)
      sym_instances  solution = `reference_annotated` of s0/symbolic/gsm_symbolic_milestones.jsonl
                     (the instance's working with the template's annotations rendered; the same
                     text rp_cert.build_problem reads for the instance's milestones)
    NLL of completion token i = -log p(token_i | everything before it), natural log, bf16 engine.

Math positions (PREREG 4.3: "a token is a math position iff any of its characters lies inside an
annotation expression <<e=v>>, a digit of a written result, or a digit of the '####' answer")
    A character of the completion is marked when it is
    (1) annotation: inside the body of an annotation, i.e. group 1 of rp_cert._ANN
        (`<<([^<>]*)>>`: every character between '<<' and '>>', brackets excluded);
    (2) written result:
        (a) the number literal that starts right after an annotation's '>>':
            -?NUM(/NUM)?  with NUM = rp_cert's number token
            (?:\\d{1,3}(?:,\\d{3})+(?!\\d)|\\d+)(?:\\.\\d+)?|\\.\\d+ ; its digits are marked.
            rp_cert reads the written result of an annotated reference step from the annotation
            itself (the value after the last '='; `_line_steps`: "the written result is the
            annotation's"); the reference writes that value a second time after '>>', and that
            copy is the written result in the running text;
        (b) only for a solution in which rp_cert.reference_milestones finds no usable annotation
            (its fallback branch): the written result of every explicit, non-degenerate equation,
            exactly as that branch takes it -- rp_cert.parse_steps(solution), evaluate(ast,
            _literal), _pick_written(step.written, value) -- located as the first number token
            after the step's equality sign that equals the picked one; its digits are marked (a
            number word has no digit: its whole span is marked);
    (3) answer: a digit inside group 1 of the first match of rp_cert._STRICT
        (`####\\s*(-?[$0-9.,]+)`) in solution + "\\n#### " + answer_line.
    A token is a math position iff its character span (fast tokenizer offsets) contains a marked
    character. NLL_ms(unit) = mean NLL over its math positions (undefined when there is none).
    BPB_ref(unit) = sum of NLL over all completion tokens / ln 2 / UTF-8 bytes of the completion.
    Per template (aggregation): mean of NLL_ms over its k > 0 instances.

Output: <out-root>/nll/<base>/<set>/<job_id>/shard_<kkkk>.jsonl.gz + .done (same marker rules as
rp_readout.py: one plan, protocol, model and code version per stream; one writer per set
directory through WRITER.lock; the weights are re-hashed against CONVERT.json before the model
loads). One record per unit: unit_id, n_prompt_tokens, n_ref_tokens, n_math, n_bytes,
nll_sum, nll_math_sum, nll_ms, bpb_ref, token_ids, nll (per token), math (0 none, 1 annotation,
2 written result, 3 answer; the highest class present in the token).

Backend (R2 spec D-R3): hf is the default and the registered backend (transformers forward pass in
bf16, length-sorted batches of --hf-batch; numerically equivalent to vllm, no engine start, no
JIT). The backend, the batch size (hf) or max_num_seqs and engine mode (vllm), the package
versions and the GPU product are part of the protocol record of a stream.

CLI
    python -I rp_nll_ms.py --model <bf16 dir> --prompts-dir <s0/prompts>
        --milestones <s0/symbolic/gsm_symbolic_milestones.jsonl> --out-root <dir> --base <label>
        --sets gsm8k_test,sym_instances [--backend hf|vllm] [--job-id ID] [--units-per-shard 500]
        [--gpu-memory-utilization 0.90] [--hf-batch 4] [--engine-mode bi|normal]
    engineering only: [--engineering] [--limit-units N] [--fake-engine]
        [--allow-code-change SHA256] [--break-stale-lock JOB_ID]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import signal
import socket
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rp_cert as C          # noqa: E402  (frozen, read-only)
import rp_readout as R       # noqa: E402

NLL_VERSION = "rp-nll-ms-1.1"
DEFAULT_BACKEND = "hf"                     # D-R3
NLL_PACKAGES = ("torch", "transformers", "vllm")
NLL_SETS = ("gsm8k_test", "sym_instances")
SYMBOLIC_MILESTONES_SHA256 = "6cecb156180db87cd010ea1b18e87dacab5f53d475aa58b7e7083e11741e1f4a"
M_NONE, M_ANN, M_RESULT, M_ANSWER = 0, 1, 2, 3
_NUM = r"(?:(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?|\.\d+)"
_AFTER = re.compile(r"-?%s(?:/%s)?" % (_NUM, _NUM))


# ----------------------------------------------------------------------------------------------
# Reference text and math positions
# ----------------------------------------------------------------------------------------------

def completion_text(solution: str, answer_line: str) -> str:
    return " " + solution + "\n#### " + answer_line


def _mark_digits(mark: bytearray, a: int, b: int, text: str, kind: int) -> int:
    n = 0
    for i in range(a, b):
        if text[i].isdigit():
            mark[i] = max(mark[i], kind)
            n += 1
    if n == 0:                               # a number word: the whole span
        for i in range(a, b):
            mark[i] = max(mark[i], kind)
    return n


def _has_usable_annotation(solution: str) -> bool:
    """rp_cert.reference_milestones' `found`."""
    return any(C._norm_value(m.group(2)) is not None for m in C._ANN_V.finditer(solution))


def _same_num(a, b) -> bool:
    return a.v == b.v and a.dec == b.dec and a.pct == b.pct and a.raw == b.raw


def plain_written_spans(solution: str) -> Tuple[List[Tuple[int, int]], int]:
    """Clause (2b): character spans (in `solution`) of the written results of the explicit,
    non-degenerate equations that rp_cert's fallback branch reads. Returns (spans, unlocated)."""
    steps = C.parse_steps(solution)
    y = solution.replace("\x01", " ")
    # the same line assembly as rp_cert.parse_steps
    lines = y.split("\n")
    segs = []                                # (base, line)
    base, i = 0, 0
    while i < len(lines):
        line = lines[i]
        while i + 1 < len(lines) and lines[i + 1].lstrip().startswith("=") and line.strip():
            i += 1
            line = line + " " + lines[i]
        segs.append((base, line))
        base += len(line) + 1
        i += 1
    spans, unlocated = [], 0
    cache: Dict[int, tuple] = {}
    for st in steps:
        if st.kind == "ann":
            continue                         # its written result is the literal after '>>' (2a)
        try:
            u = C.evaluate(st.ast, C._literal)
        except (C.Degenerate, ZeroDivisionError):
            continue
        num, _sign = C._pick_written(st.written, u)
        si = max(j for j, (b, _l) in enumerate(segs) if b <= st.pos)
        if si not in cache:
            b0, line = segs[si]
            # annotations are replaced by one placeholder character before tokenising
            pos_map, parts, last = [], [], 0
            for m in C._ANN.finditer(line):
                parts.append(line[last:m.start()])
                pos_map.extend(range(last, m.start()))
                parts.append("\x01")
                pos_map.append(m.start())
                last = m.end()
            parts.append(line[last:])
            pos_map.extend(range(last, len(line) + 1))
            line2 = "".join(parts)
            toks = [t for t in C.tokenize(line2, "y", ()) if t[0] != "A"]
            cache[si] = (b0, toks, pos_map)
        b0, toks, pos_map = cache[si]
        rel = st.pos - b0                    # position of the equality token in line2
        hit = None
        for t in toks:
            if t[0] == "N" and t[2] >= rel and _same_num(t[1], num):
                hit = t
                break
        if hit is None:
            unlocated += 1
            continue
        spans.append((b0 + pos_map[hit[2]], b0 + pos_map[hit[3] - 1] + 1))
    return spans, unlocated


def math_char_marks(solution: str, answer_line: str) -> Tuple[bytearray, dict]:
    """Marks (one byte per character of completion_text(solution, answer_line)) and counts."""
    text = completion_text(solution, answer_line)
    off = 1                                  # the leading space
    mark = bytearray(len(text))
    info = {"annotations": 0, "results_after_annotation": 0, "results_plain": 0,
            "plain_unlocated": 0, "fallback": False, "answer_digits": 0}
    for m in C._ANN.finditer(solution):
        info["annotations"] += 1
        for i in range(m.start(1), m.end(1)):
            mark[off + i] = max(mark[off + i], M_ANN)
        m2 = _AFTER.match(solution, m.end())
        if m2 is not None:
            info["results_after_annotation"] += 1
            _mark_digits(mark, off + m2.start(), off + m2.end(), text, M_RESULT)
    if not _has_usable_annotation(solution):
        info["fallback"] = True
        spans, unloc = plain_written_spans(solution)
        info["plain_unlocated"] = unloc
        for a, b in spans:
            info["results_plain"] += 1
            _mark_digits(mark, off + a, off + b, text, M_RESULT)
    m = C._STRICT.search(text[off:])
    if m is not None:
        info["answer_digits"] = _mark_digits(mark, off + m.start(1), off + m.end(1), text,
                                             M_ANSWER)
    return mark, info


def token_classes(offsets: Sequence[Tuple[int, int]], mark: bytearray) -> List[int]:
    """Per token: the highest mark among the characters of its span (0 = not a math position)."""
    out = []
    for a, b in offsets:
        out.append(max(mark[a:b]) if b > a else 0)
    return out


class Unit(object):
    __slots__ = ("unit_id", "prompt_ids", "ref_ids", "classes", "n_bytes", "info")

    def __init__(self, unit_id, prompt_ids, ref_ids, classes, n_bytes, info):
        self.unit_id, self.prompt_ids, self.ref_ids = unit_id, prompt_ids, ref_ids
        self.classes, self.n_bytes, self.info = classes, n_bytes, info


def build_unit(tok, unit_id: str, prompt: str, solution: str, answer_line: str) -> Unit:
    comp = completion_text(solution, answer_line)
    p_ids = R.prompt_ids(tok, prompt)
    r_ids, offs = R.encode_with_offsets(tok, comp)
    if R.BOS_ID in r_ids or R.EOS_ID in r_ids:
        raise R.ProtocolError("reference of %s encodes to a special token" % unit_id)
    mark, info = math_char_marks(solution, answer_line)
    cls = token_classes(offs, mark)
    if len(p_ids) + len(r_ids) + 1 > R.MAX_MODEL_LEN:
        raise R.ProtocolError("%s: prompt + reference exceeds %d tokens" % (unit_id,
                                                                            R.MAX_MODEL_LEN))
    return Unit(unit_id, p_ids, r_ids, cls, len(comp.encode("utf-8")), info)


def load_references(set_name: str, rows: Sequence[dict], milestones_path: Optional[str],
                    verify_sha: bool = True) -> List[Tuple[str, str]]:
    """(solution, answer_line) per row."""
    if set_name == "gsm8k_test":
        return [(r["reference"], r["answer_line"]) for r in rows]
    if set_name == "sym_instances":
        if not milestones_path:
            raise SystemExit("--milestones is required for sym_instances")
        if verify_sha and R.sha256_file(milestones_path) != SYMBOLIC_MILESTONES_SHA256:
            raise R.ProtocolError("%s differs from the frozen milestone file" % milestones_path)
        ms = {m["id"]: m for m in R.read_jsonl(milestones_path)}
        out = []
        for r in rows:
            m = ms[r["id"]]
            if m.get("reference_annotated") is None:
                raise R.ProtocolError("%s has no reference_annotated" % r["id"])
            if m["answer_line"] != r["answer_line"]:
                raise R.ProtocolError("%s: answer line differs between files" % r["id"])
            out.append((m["reference_annotated"], m["answer_line"]))
        return out
    raise SystemExit("NLL_ms is defined for %s only" % (NLL_SETS,))


def unit_record(u: Unit, nll: Sequence[float]) -> dict:
    if len(nll) != len(u.ref_ids):
        raise R.ProtocolError("%s: %d NLL values for %d tokens" % (u.unit_id, len(nll),
                                                                  len(u.ref_ids)))
    if not all(math.isfinite(x) and x >= -1e-6 for x in nll):
        raise R.ProtocolError("%s: non-finite or negative NLL" % u.unit_id)
    n_math = sum(1 for c in u.classes if c)
    s_all = float(sum(nll))
    s_math = float(sum(x for x, c in zip(nll, u.classes) if c))
    return {"unit_id": u.unit_id, "n_prompt_tokens": len(u.prompt_ids),
            "n_ref_tokens": len(u.ref_ids), "n_math": n_math, "n_bytes": u.n_bytes,
            "nll_sum": s_all, "nll_math_sum": s_math,
            "nll_ms": (s_math / n_math) if n_math else None,
            "bpb_ref": s_all / math.log(2.0) / u.n_bytes,
            "token_ids": list(u.ref_ids), "nll": [round(float(x), 6) for x in nll],
            "math": list(u.classes), "mask_info": u.info}


# ----------------------------------------------------------------------------------------------
# Scorers
# ----------------------------------------------------------------------------------------------

class VllmScorer(object):
    """Prompt log-probabilities of the vLLM engine (bf16)."""
    backend = "vllm"

    def __init__(self, model_dir: str, gpu_memory_utilization: float = 0.90,
                 max_num_seqs: int = 64, tensor_parallel_size: int = 1,
                 mode: str = R.REGISTERED_ENGINE_MODE):
        self.mode, self.max_num_seqs = mode, max_num_seqs
        self.env = R.engine_env(mode)
        from vllm import LLM, SamplingParams
        from vllm.inputs import TokensPrompt
        from vllm.sampling_params import RequestOutputKind
        self._TP = TokensPrompt
        self._sp = SamplingParams(n=1, temperature=1.0, top_p=1.0, top_k=0, max_tokens=1, seed=0,
                                  prompt_logprobs=1, detokenize=False,
                                  output_kind=RequestOutputKind.FINAL_ONLY)
        self.llm = LLM(model=model_dir, tokenizer=model_dir, dtype="bfloat16", seed=0,
                       tensor_parallel_size=tensor_parallel_size,
                       gpu_memory_utilization=gpu_memory_utilization,
                       max_model_len=R.MAX_MODEL_LEN, max_num_seqs=max_num_seqs,
                       enable_prefix_caching=False, trust_remote_code=False,
                       **R.engine_llm_kwargs(mode))
        R.engine_env_assert(mode)

    def score(self, units: Sequence[Unit]) -> List[List[float]]:
        prompts = [self._TP(prompt_token_ids=list(u.prompt_ids) + list(u.ref_ids)) for u in units]
        outs = self.llm.generate(prompts, self._sp, use_tqdm=False)
        res = []
        for u, o in zip(units, outs):
            pl = o.prompt_logprobs
            seq = list(u.prompt_ids) + list(u.ref_ids)
            if pl is None or len(pl) != len(seq):
                raise R.ProtocolError("%s: engine returned no / misaligned prompt logprobs"
                                      % u.unit_id)
            nll = []
            for i in range(len(u.prompt_ids), len(seq)):
                d = pl[i]
                if d is None or seq[i] not in d:
                    raise R.ProtocolError("%s: no logprob for the token at %d" % (u.unit_id, i))
                nll.append(-float(d[seq[i]].logprob))
            res.append(nll)
        return res


class HFScorer(object):
    """transformers forward pass in bf16 (fallback and cross-check of the vLLM numbers)."""
    backend = "hf"

    def __init__(self, model_dir: str, batch: int = 4, device: str = "cuda"):
        import torch
        from transformers import AutoModelForCausalLM
        self.torch = torch
        try:
            m = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16)
        except TypeError:
            m = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16)
        self.model = m.to(device).eval()
        self.device, self.batch = device, batch

    def score(self, units: Sequence[Unit]) -> List[List[float]]:
        torch = self.torch
        order = sorted(range(len(units)),
                       key=lambda i: len(units[i].prompt_ids) + len(units[i].ref_ids))
        res: List[Optional[List[float]]] = [None] * len(units)
        with torch.no_grad():
            for a in range(0, len(order), self.batch):
                idx = order[a:a + self.batch]
                seqs = [list(units[i].prompt_ids) + list(units[i].ref_ids) for i in idx]
                L = max(len(s) for s in seqs)
                x = torch.full((len(seqs), L), R.EOS_ID, dtype=torch.long)
                mask = torch.zeros((len(seqs), L), dtype=torch.long)
                for j, s in enumerate(seqs):         # right padding: causal, pads are never read
                    x[j, :len(s)] = torch.tensor(s)
                    mask[j, :len(s)] = 1
                logits = self.model(input_ids=x.to(self.device),
                                    attention_mask=mask.to(self.device)).logits
                for j, i in enumerate(idx):
                    p, n = len(units[i].prompt_ids), len(seqs[j])
                    lp = torch.log_softmax(logits[j, p - 1:n - 1].float(), dim=-1)
                    tgt = torch.tensor(seqs[j][p:], device=lp.device)
                    res[i] = (-lp.gather(1, tgt[:, None])[:, 0]).tolist()
        return res      # type: ignore[return-value]


class FakeScorer(object):
    backend = "fake"
    synthetic = True
    batch = 4

    def score(self, units: Sequence[Unit]) -> List[List[float]]:
        return [[0.5 + ((t * 31 + i) % 17) / 10.0 for i, t in enumerate(u.ref_ids)]
                for u in units]


# ----------------------------------------------------------------------------------------------
# Shards
# ----------------------------------------------------------------------------------------------

def nll_plan(set_name: str, units: Sequence[Unit], per_shard: int) -> R.Plan:
    shards = tuple((a, min(len(units), a + per_shard)) for a in range(0, len(units), per_shard))
    pid = R.sha256_json({"v": NLL_VERSION, "set": set_name, "per_shard": per_shard,
                         "units": [[u.unit_id, len(u.prompt_ids), len(u.ref_ids)]
                                   for u in units]})
    return R.Plan(set_name, 1, per_shard, shards, pid)


def nll_engine_block(backend: str, hf_batch: int = 4, max_num_seqs: int = 64,
                     mode: str = R.REGISTERED_ENGINE_MODE, gpu_name: Optional[str] = None,
                     versions: Optional[Dict[str, Optional[str]]] = None,
                     gpu_memory_utilization: float = R.DEFAULT_GPU_MEMORY_UTILIZATION) -> dict:
    """The `engine` part of the NLL protocol: what can change a scored log-probability."""
    if backend == "fake":
        return {"backend": "fake", "fake": True, "hf_batch": int(hf_batch),
                "versions": {n: None for n in NLL_PACKAGES}, "gpu_name": "fake"}
    if versions is None:
        versions = R.package_versions(NLL_PACKAGES)
    if backend == "hf":
        return {"backend": "hf", "fake": False, "hf_batch": int(hf_batch), "dtype": "bfloat16",
                "padding": "right, length-sorted batches", "versions": dict(versions),
                "gpu_name": gpu_name}
    if backend == "vllm":
        blk = R.engine_block(mode, max_num_seqs, 1, gpu_name,
                             gpu_memory_utilization=gpu_memory_utilization)
        blk.update({"backend": "vllm", "enable_prefix_caching": False,
                    "versions": dict(blk["versions"], **versions)})
        return blk
    raise ValueError("unknown backend %r" % (backend,))


def nll_protocol(base: str, set_name: str, backend: str, engine: Optional[dict] = None) -> dict:
    if engine is None:
        if backend != "fake":
            raise R.ProtocolError("nll_protocol: a real backend needs its engine block")
        engine = nll_engine_block("fake")
    return {"nll_version": NLL_VERSION, "base": base, "set": set_name, "backend": backend,
            "completion": "' ' + solution + '\\n#### ' + answer_line", "dtype": "bfloat16",
            "cert_version": C.CERT_VERSION, "engine": engine}


def nll_code_sha256() -> Dict[str, str]:
    return {os.path.basename(f): R.sha256_file(f) for f in
            (os.path.abspath(__file__), os.path.abspath(R.__file__), os.path.abspath(C.__file__))}


def run_nll_set(scorer, base: str, set_name: str, units: Sequence[Unit], out_root: str,
                job_id: str, model_fp: str, per_shard: int = 500,
                extra_marker: Optional[dict] = None, engine_info: Optional[dict] = None,
                allow_code_change: Sequence[str] = ()) -> dict:
    plan = nll_plan(set_name, units, per_shard)
    protocol = nll_protocol(base, set_name, scorer.backend, engine_info)
    sdir = R.set_dir(out_root, "nll/%s" % base, set_name)
    code = nll_code_sha256()
    todo, n_done = R.todo_shards(sdir, plan, protocol, model_fp, code, allow_code_change)
    job_dir = os.path.join(sdir, job_id)
    stats = {"set": set_name, "shards": len(plan.shards), "done_before": n_done,
             "written": 0, "units": 0, "units_without_math": 0}
    eng = protocol["engine"]
    for k in todo:
        a, b = plan.shards[k]
        t0 = time.time()
        nll = scorer.score(units[a:b])
        recs = [unit_record(u, x) for u, x in zip(units[a:b], nll)]
        marker = {"plan_id": plan.plan_id, "protocol": protocol,
                  "protocol_sha256": R.sha256_json(protocol), "model_fingerprint": model_fp,
                  "unit_range": [a, b], "job_id": job_id, "host": socket.gethostname(),
                  "seconds": round(time.time() - t0, 2),
                  "node_clock_end": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                  "time_end": round(time.time(), 3),
                  "backend": scorer.backend, "units_per_shard": int(per_shard),
                  "hf_batch": eng.get("hf_batch"), "max_num_seqs": eng.get("max_num_seqs"),
                  "versions": eng.get("versions"),
                  "code_sha256": code,
                  "allow_code_change": sorted(x for x in allow_code_change if x) or None,
                  "synthetic": bool(getattr(scorer, "synthetic", False))}
        if extra_marker:
            marker.update(extra_marker)
        R.write_shard(job_dir, k, recs, marker)
        stats["written"] += 1
        stats["units"] += len(recs)
        stats["units_without_math"] += sum(1 for r in recs if r["n_math"] == 0)
        R.log("nll %s %s shard %d/%d: %d units, %.1f s" % (base, set_name, k + 1,
                                                          len(plan.shards), len(recs),
                                                          time.time() - t0))
    return stats


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="RouteProgress teacher-forced NLL_ms / BPB_ref pass")
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts-dir", required=True)
    ap.add_argument("--milestones", default=None,
                    help="s0/symbolic/gsm_symbolic_milestones.jsonl (sym_instances)")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--sets", default="gsm8k_test,sym_instances")
    ap.add_argument("--backend", default=DEFAULT_BACKEND, choices=["hf", "vllm"],
                    help="hf (default, the registered backend, D-R3) or vllm")
    ap.add_argument("--engine-mode", default=R.REGISTERED_ENGINE_MODE,
                    choices=list(R.ENGINE_MODES), help="vllm backend only")
    ap.add_argument("--job-id", default=None)
    ap.add_argument("--units-per-shard", type=int, default=500)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--max-num-seqs", type=int, default=64)
    ap.add_argument("--hf-batch", type=int, default=4)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--engineering", action="store_true")
    ap.add_argument("--limit-units", type=int, default=None, help="engineering only")
    ap.add_argument("--fake-engine", action="store_true", help="engineering only")
    ap.add_argument("--allow-code-change", action="append", default=[], metavar="SHA256",
                    help="engineering only: continue a stream whose markers carry this old code "
                    "sha256")
    ap.add_argument("--break-stale-lock", default=None, metavar="JOB_ID",
                    help="engineering only: take over a WRITER.lock that squeue cannot check "
                    "('unreadable': a lock that is not JSON)")
    ap.add_argument("--no-verify", action="store_true", help=argparse.SUPPRESS)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    R.check_label(args.base, "base")
    sets = [s for s in args.sets.split(",") if s]
    if not sets or any(s not in NLL_SETS for s in sets) or len(set(sets)) != len(sets):
        raise SystemExit("--sets must be distinct names of %s" % (NLL_SETS,))
    eng = "/eng/" in (os.path.abspath(args.out_root) + "/")
    if args.engineering != eng:
        raise SystemExit("engineering output goes under a path containing /eng/ and needs "
                         "--engineering; registered output must not contain /eng/")
    if (args.limit_units is not None or args.fake_engine or args.no_verify
            or args.allow_code_change or args.break_stale_lock is not None) \
            and not args.engineering:
        raise SystemExit("--limit-units / --fake-engine / --no-verify / --allow-code-change / "
                         "--break-stale-lock need --engineering")
    if args.units_per_shard <= 0 or args.hf_batch <= 0:
        raise SystemExit("--units-per-shard and --hf-batch must be positive")
    job_id = R.check_label(args.job_id or R.default_job_id(), "job id")
    old_handler = signal.signal(signal.SIGTERM, R._on_term)
    try:
        return _main(args, sets, job_id)
    finally:
        R._cleanup()                         # ignores SIGTERM while it runs; releases the locks
        signal.signal(signal.SIGTERM, old_handler)


def _main(args, sets, job_id) -> int:
    R.setup_node_cache("%s_nll" % job_id)
    verify = not args.no_verify
    model_fp, fp_info = R.model_fingerprint(args.model, require_bf16=verify)
    tok = R.load_tokenizer(args.tokenizer or args.model, verify_sha=verify)
    data = {}
    for s in sets:
        rows = R.load_units(s, args.prompts_dir, verify_sha=verify)
        refs = load_references(s, rows, args.milestones, verify_sha=verify)
        if args.limit_units is not None:
            rows, refs = rows[:args.limit_units], refs[:args.limit_units]
        data[s] = [build_unit(tok, r["id"], r["prompt"], sol, al)
                   for r, (sol, al) in zip(rows, refs)]
        R.log("%s: %d units, %d reference tokens, %d math positions, %d units without one"
              % (s, len(data[s]), sum(len(u.ref_ids) for u in data[s]),
                 sum(sum(1 for c in u.classes if c) for u in data[s]),
                 sum(1 for u in data[s] if not any(u.classes))))
    backend = "fake" if args.fake_engine else args.backend
    gpu_ids = R._own_gpu_ids()
    if args.fake_engine:
        engine_info = nll_engine_block("fake", args.hf_batch)
    else:
        gpu_name, why = R.gpu_product(gpu_ids)
        if gpu_name is None:
            raise R.ProtocolError("the GPU product name is part of the protocol and could not "
                                  "be read: %s" % why)
        engine_info = nll_engine_block(backend, args.hf_batch, args.max_num_seqs,
                                       args.engine_mode, gpu_name,
                                       gpu_memory_utilization=args.gpu_memory_utilization)
    code = nll_code_sha256()
    todo = {}
    for s in sets:
        plan = nll_plan(s, data[s], args.units_per_shard)
        sdir = R.set_dir(args.out_root, "nll/%s" % args.base, s)
        todo[s], _ = R.todo_shards(sdir, plan, nll_protocol(args.base, s, backend, engine_info),
                                   model_fp, code, args.allow_code_change)
        if not todo[s]:
            R.log("nll %s %s: nothing to do" % (args.base, s))
    if not any(todo.values()):
        return 0
    locks = {s: R.acquire_writer_lock(R.set_dir(args.out_root, "nll/%s" % args.base, s), job_id,
                                      args.engineering, args.break_stale_lock)
             for s in sets if todo[s]}
    # before the model loads: the weights as read on this node, the GPU it will use
    wcheck = {"skipped": "--no-verify"} if args.no_verify else R.weight_check(args.model)
    gpu_pre = R.gpu_identity(gpu_ids, fake=args.fake_engine)
    R.log("weight check: %s" % json.dumps(wcheck, sort_keys=True))
    R.log("GPU identity (start): %s" % json.dumps(gpu_pre, sort_keys=True))
    scorer = None
    try:
        if args.fake_engine:
            scorer = FakeScorer()
        elif args.backend == "vllm":
            os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            scorer = VllmScorer(args.model, args.gpu_memory_utilization, args.max_num_seqs,
                                mode=args.engine_mode)
        else:
            os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            scorer = HFScorer(args.model, args.hf_batch)
        for s in sets:
            if not todo[s]:
                continue
            st = run_nll_set(scorer, args.base, s, data[s], args.out_root, job_id, model_fp,
                             args.units_per_shard,
                             {"model": os.path.abspath(args.model), "model_info": fp_info,
                              "engineering": bool(args.engineering), "gpu": gpu_pre,
                              "weight_check": wcheck, "writer_lock": locks.get(s),
                              "engine_env": getattr(scorer, "env", None)},
                             engine_info, args.allow_code_change)
            R.log("%s" % st)
        R.log("GPU identity (end): %s" % json.dumps(R.gpu_identity(gpu_ids,
                                                                   fake=args.fake_engine),
                                                    sort_keys=True))
    finally:
        scorer = None
        R._cleanup()
    return 0


if __name__ == "__main__":
    sys.exit(main())
