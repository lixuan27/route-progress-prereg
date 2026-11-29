#!/usr/bin/env python3
"""rp_readout.py -- the reading sampler of RouteProgress (PREREG v1.0 sections 3.3, 4.3, 5 "Evaluation",
11 "Output isolation"; week1_engineering.yaml E9; hardened by ops/v11/R2_SPEC.md, decisions D-R1..D-R5).
vLLM 0.24 offline engine, bf16 weights.

No vllm / torch / tokenizers import at module level: planning, seeds, shard bookkeeping and the
marker logic run on any Python >= 3.9 (the Mac test suite uses a fake engine and a stub tokenizer).

Prompt sets (files of s0/prompts/, sha256 pinned below = s0/prompts/SHA256SUMS)
    gsm8k_test     gsm8k_test_prompts.jsonl, 1,319 units
    sym_instances  gsm_symbolic_prompts.jsonl, 5,000 units
    sym_originals  gsm_symbolic_originals_prompts.jsonl, 100 units
    p3             the first 256 rows of gsm8k_test_prompts.jsonl (P3 protocol, T = 0.4)

Modes and samples per unit
    readout  base readout (G0-R, E1): gsm8k_test 64, sym_instances 8, sym_originals 256, p3 64
    eval     evaluation of one RL save (run, step): sym_instances 8, sym_originals 64, gsm8k_test 64

Protocol (main): prompt ids = [BOS 128000] + tokenizer.encode(prompt, add_special_tokens=False);
temperature 1.0 (p3: 0.4), top_p 1, top_k off, <= 512 new tokens, stop strings "Question:", "</s>",
"<|im_end|>" (cut from the text, vLLM include_stop_str_in_output = False) or EOS 128001. One engine
request per sample (n = 1) with its own seed, so a draw does not depend on request batching.

Engine mode (D-R1; --engine-mode, default and registered value "bi")
    bi      VLLM_BATCH_INVARIANT=1, TORCHINDUCTOR_DETERMINISTIC=1 and the Inductor compile options
            deterministic = True, combo_kernels = False, benchmark_combo_kernel = False
    normal  VLLM_BATCH_INVARIANT=0, TORCHINDUCTOR_DETERMINISTIC=0, vLLM's own compile options (the
            pre-declared fallback of D-R5)
    engine_env() sets these explicitly and removes every other inherited VLLM_* / TORCHINDUCTOR_* /
    CUBLAS* / TORCHDYNAMO_* / TORCH_COMPILE_* / TRITON_* variable and NVIDIA_TF32_OVERRIDE unless
    it is on its allow-list. The mode, these values, the package versions, max_num_seqs,
    gpu_memory_utilization, prefix caching, the attention backend, the GPU product and the shard
    token budget are part of the protocol record, hence of protocol_sha256: a stream never mixes
    them.

Seeds (family rp-seed-v1: h63(tag) = first 8 bytes of sha256(tag), big-endian, lowest 63 bits)
    readout  request seed = h63("readout:{base}:{set}:{unit_id}:{sample_index}")
             recorded sampler seed of the (base, set) = h63("readout:{base}:{set}")
    eval     sampler seed  = eval_seed(run, step)             = h63("eval:{run}:{step}")
             shard seed    = eval_shard_seed(run, step, K)    = h63("eval:{run}:{step}:{K}")
             request seed  = h63("eval:{run}:{step}:{K}:{pos}")   (pos = position of the request in
             its shard; EXTENSION of the frozen family by one field, needed because the engine takes
             one seed per request; K = EVAL_SHARD_BASE[set] + shard index, so the shards of the sets
             of one evaluation never share a seed)
    canary   request seed  = h63("canary:{model_fingerprint}:{unit_id}:{k}")
    The prefixes "readout:", "eval:" and "canary:" are distinct, and distinct from the rollout tags,
    which start with a digit.

Canary (D-R2): the first 32 units of the first set x 4 canary seeds, T = 1.0, <= 64 new tokens, all
    128 requests in one generate call; hash = sha256 of the canonical JSON of
    [(unit_id, k, seed, token_ids)]. Every engine draws it before its first shard (phase "pre"),
    again after the samples of EVERY shard and before that shard's marker is written (phase "post",
    seq = 1, 2, ...; the marker carries canary.post_seq), and once more after its last shard (phase
    "post", final). So no marker exists whose samples were not followed by a passing canary of the
    same engine, also when the job is ended by SIGTERM (review finding C2).
    The pre-canaries of the engines of a job must agree with each other and with the reference of the
    registry <out-root>/canary/<model_fingerprint>.jsonl (bi: equal hash). In normal mode (the D-R5
    fallback only) every canary is RECORD-ONLY (ops/v11/P_SPEC.md D-P1): the identity counts are
    written to the registry and gate nothing -- no exit 42 / 43 from a normal-mode count; the
    decision's result is "record_only". A reference is established when two engines on two GPU
    UUIDs agree; a registered run whose engines do not sit on distinct, readable GPU UUIDs is
    refused (exit 1). Disagreement: no shard is written, the node compile caches are kept under
    <out-root>/canary/diag/<job>/, exit code 42. A post-canary that differs from the engine's own
    pre-canary: the shard just drawn is not written, that engine's markers of this job are renamed
    to *.done.suspect, exit code 43. Registered (non-engineering) runs need >= 2 engines.
    A reference is never rewritten; `rp_readout.py revoke-reference --out-root D
    --model-fingerprint FP --reference-rid RID --reason TEXT` appends a "revoke" record, after
    which that reference is skipped and the aggregator counts no shard that was checked against it.

Before an engine starts: sha256 of every weight file against CONVERT.json (refusal on mismatch) and
the GPU's identity and health counters (nvidia-smi; recorded, never a refusal).

Shards and markers
    A shard is a contiguous block of whole units; its cost estimate is
    sum over units of (n_samples * 512 + prompt tokens) and stays <= --shard-token-budget (default
    3,000,000 token-equivalents, D-R3). The plan is a pure function of
    (set, samples per unit, budget, unit ids, prompt token counts); its sha256 is the plan id.
    Output directory of a (base | run-step, set, mode):
        <out-root>/readout/<base>/<set>/<job_id>/     or     <out-root>/eval/<run>/step_<SSS>/<set>/<job_id>/
    Each shard is written as shard_<kkkk>.jsonl.gz (temporary name, fsync, atomic rename) and then
    shard_<kkkk>.done (JSON marker, atomic rename). A shard whose .done exists in ANY job directory of
    the same output directory is skipped; a marker with another plan id, protocol, model fingerprint
    or code sha256 is an error (nothing is mixed silently; D-R4). One writer per set directory:
    WRITER.lock (created with its content in one step: an O_CREAT|O_EXCL temporary file hard-linked
    to the lock name), taken over only from the same job id or from a job that squeue shows neither
    pending nor running, and only under the exclusive take-over marker WRITER.lock.takeover after
    the lock was read again and found unchanged. One record per sample:
        unit_id, sample_index, seed, token_ids, text, finish_reason, stop_str, stop_token, n_prompt_tokens

CLI
    python -I rp_readout.py --model <bf16 dir> --prompts-dir <s0/prompts> --out-root <dir>
        --mode readout --base <label> --sets gsm8k_test,sym_instances,sym_originals,p3
    python -I rp_readout.py --model <exported save, bf16> --prompts-dir <s0/prompts> --out-root <dir>
        --mode eval --run <base__lrTAG__sSEED> --step <0|20|...|100> --sets sym_instances,sym_originals
    common: [--job-id ID] [--gpus 0,1,..] [--tensor-parallel-size 1] [--shard-token-budget N]
            [--engine-mode bi|normal] [--canary-only] [--max-num-seqs 256]
            [--gpu-memory-utilization 0.90] [--other-runs r1,r2,..] [--plan-only]
    engineering only (--engineering, out-root under /eng/): [--limit-units N] [--max-shards N]
            [--fake-engine] [--no-canary] [--canary-min-identical N] [--allow-code-change SHA256]
            [--break-stale-lock JOB_ID | unreadable]
    Exit codes: 0 done; 42 pre-canary disagreement; 43 post-canary differs; other non-zero: error
    (1 also for a registered run whose engines are not on distinct, readable GPU UUIDs).
"""
from __future__ import annotations

import argparse
import atexit
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

READOUT_VERSION = "rp-readout-1.2"
SEED_RULE = "rp-seed-v1"
MASK63 = (1 << 63) - 1
BOS_ID, EOS_ID = 128000, 128001
STOPS = ("Question:", "</s>", "<|im_end|>")
MAX_NEW = 512
MAX_MODEL_LEN = 2048                      # longest prompt 1,404 + 512 = 1,916
DEFAULT_SHARD_TOKEN_BUDGET = 3_000_000    # D-R3: worst case 1,121 s per shard at 3.4B (review N1)
NODE_CACHE_MIN_FREE = 20 * (1 << 30)

# ---- engine (D-R1). Everything here that can change a sampled token is in the protocol record.
ENGINE_MODES = ("bi", "normal")
REGISTERED_ENGINE_MODE = "bi"
ENGINE_ENV = {
    "bi": {"VLLM_USE_FLASHINFER_SAMPLER": "0", "VLLM_BATCH_INVARIANT": "1",
           "TORCHINDUCTOR_DETERMINISTIC": "1"},
    "normal": {"VLLM_USE_FLASHINFER_SAMPLER": "0", "VLLM_BATCH_INVARIANT": "0",
               "TORCHINDUCTOR_DETERMINISTIC": "0"},
}
# torch._inductor options passed through vLLM's compilation_config (None: vLLM's defaults)
INDUCTOR_COMPILE_CONFIG = {
    "bi": {"deterministic": True, "combo_kernels": False, "benchmark_combo_kernel": False},
    "normal": None,
}
# Inherited variables that can change what an engine computes: removed unless kept below. Review
# finding P2 added the torch.compile / dynamo / triton switches and the TF32 override
# (TORCH_COMPILE_DISABLE=1 turns the compiled path off altogether, with an unchanged protocol).
ENGINE_ENV_PREFIXES = ("VLLM_", "TORCHINDUCTOR_", "CUBLAS", "TORCHDYNAMO_", "TORCH_COMPILE_",
                       "TRITON_")
ENGINE_ENV_EXACT = ("NVIDIA_TF32_OVERRIDE",)
# inherited variables of those prefixes that are kept: telemetry switches, the cache / socket
# paths that setup_node_cache points into the node cache, and triton's tool-chain paths (their
# values are logged and recorded in the markers' engine_env)
ENGINE_ENV_KEEP = ("VLLM_NO_USAGE_STATS", "VLLM_DO_NOT_TRACK", "VLLM_CACHE_ROOT",
                   "VLLM_RPC_BASE_PATH", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR",
                   "TRITON_PTXAS_PATH", "TRITON_CUOBJDUMP_PATH", "TRITON_NVDISASM_PATH",
                   "TRITON_LIBCUDA_DIRS", "TRITON_CUDACRT_PATH", "TRITON_CUDART_PATH",
                   "TRITON_HOME")
DEFAULT_GPU_MEMORY_UTILIZATION = 0.90
ATTENTION_BACKEND = "FLASH_ATTN"
ENABLE_PREFIX_CACHING = True
ENGINE_PACKAGES = ("vllm", "torch", "transformers", "triton")

# ---- canary (D-R2)
CANARY_VERSION = "rp-canary-1.2"
CANARY_UNITS, CANARY_PER_UNIT, CANARY_MAX_NEW, CANARY_TEMPERATURE = 32, 4, 64, 1.0
# The calibration value of ops/v11/normal_canary_threshold.json (118 of 128). It GATES NOTHING since package P
# (ops/v11/P_SPEC.md D-P1): on real canaries two healthy normal-mode engines agreed on 106-119 of 128 requests
# (ops/v11/R2_SMOKE_RUNBOOK.md, jobs 600656 / 600712), so no identity threshold separates a healthy engine from
# the known outlier. It stays as the default of the (ignored) option --canary-min-identical and as a record.
NORMAL_CANARY_MIN_IDENTICAL = 118
# What a canary comparison decides per engine mode. bi: exact identity (sha256), a disagreement is exit 42 / 43.
# normal (the D-R5 fallback only): record-only. Pre- and post-canaries are drawn and their identity counts are
# recorded, but no count ends a job: no exit 42 / 43 from a normal-mode identity count, the decision's result is
# "record_only" and a post-canary's status is "record_only". Integrity in the fallback rests on the weight
# check, the GPU identity / health records and the aggregator's checks, which is weaker than in bi mode.
CANARY_GATE = {"bi": "exact", "normal": "record_only"}
EXIT_CANARY_MISMATCH, EXIT_CANARY_POST = 42, 43
LOCK_NAME = "WRITER.lock"
LOCK_TAKEOVER_SUFFIX = ".takeover"          # exclusive marker held during a take-over (finding C1)
LOCK_UNREADABLE = "unreadable"              # --break-stale-lock value for a lock that is not JSON

PROMPT_FILES = {
    "gsm8k_test_prompts.jsonl": "9c7bfb0f360b2f18d457351ad546f2351c540710739a59b0485035985da9bc01",
    "gsm_symbolic_prompts.jsonl": "ecfdde3e9482f3caddda1c546879688f0ca629bda6d78679751bc7f2a7743e60",
    "gsm_symbolic_originals_prompts.jsonl":
        "0e0e299dd62ddec424a17c84fa3bc48c937abe5a516d750ddcc61e975961d02d",
}
TOKENIZER_SHA256 = "6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b"


class SetSpec(NamedTuple):
    name: str
    file: str
    n_units: int
    limit: Optional[int]            # take the first `limit` rows of the file
    temperature: float
    n_readout: Optional[int]        # samples per unit in a base readout (None: not part of it)
    n_eval: Optional[int]           # samples per unit in an RL evaluation
    max_prompt_tokens: int          # BOS included; s0/prompts/token_counts.json


SETS: Dict[str, SetSpec] = {
    "gsm8k_test": SetSpec("gsm8k_test", "gsm8k_test_prompts.jsonl", 1319, None, 1.0, 64, 64, 1404),
    "sym_instances": SetSpec("sym_instances", "gsm_symbolic_prompts.jsonl", 5000, None, 1.0, 8, 8,
                             1255),
    "sym_originals": SetSpec("sym_originals", "gsm_symbolic_originals_prompts.jsonl", 100, None,
                             1.0, 256, 64, 1245),
    "p3": SetSpec("p3", "gsm8k_test_prompts.jsonl", 256, 256, 0.4, 64, None, None),
}
# first shard number of each set inside one evaluation (eval_shard_seed's third argument)
EVAL_SHARD_BASE = {"sym_instances": 0, "sym_originals": 10000, "gsm8k_test": 20000}
EVAL_STEPS = (0, 20, 40, 60, 80, 100)
_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+\-]*")
_RUN = re.compile(r"(?P<base>[A-Za-z0-9][A-Za-z0-9._+\-]*?)__lr(?P<lr>[A-Za-z0-9.]+)__s(?P<seed>\d+)")


class ProtocolError(RuntimeError):
    """A condition under which continuing would mix or corrupt registered outputs."""


def log(msg: str) -> None:
    print("[%s %s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), socket.gethostname(), msg),
          flush=True)


# ----------------------------------------------------------------------------------------------
# Seeds (identical to s0/rl_recipe/rp_seed.py; tests/test_readout_pipeline.py checks the equality)
# ----------------------------------------------------------------------------------------------

def h63(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("ascii")).digest()[:8], "big") & MASK63


def check_label(x: str, what: str) -> str:
    if not isinstance(x, str) or not _LABEL.fullmatch(x):
        raise ValueError("%s must match %s, got %r" % (what, _LABEL.pattern, x))
    return x


def parse_run(run: str) -> dict:
    """rp.run = "{base}__lr{lr_tag}__s{rl_seed}" (week1_engineering.yaml)."""
    m = _RUN.fullmatch(run or "")
    if m is None:
        raise ValueError("run must be '<base>__lr<tag>__s<rl_seed>', got %r" % (run,))
    return {"base": m.group("base"), "lr_tag": m.group("lr"), "rl_seed": m.group("seed")}


def readout_seed(base: str, set_name: str, unit_id: str, sample_index: int) -> int:
    check_label(base, "base")
    check_label(unit_id, "unit_id")
    if set_name not in SETS:
        raise ValueError("unknown set %r" % (set_name,))
    if int(sample_index) != sample_index or sample_index < 0:
        raise ValueError("sample_index must be a non-negative integer")
    return h63("readout:%s:%s:%s:%d" % (base, set_name, unit_id, sample_index))


def readout_sampler_seed(base: str, set_name: str) -> int:
    check_label(base, "base")
    return h63("readout:%s:%s" % (base, set_name))


def eval_seed(run: str, step: int) -> int:
    parse_run(run)
    return h63("eval:%s:%d" % (run, _nonneg(step, "step")))


def eval_shard_seed(run: str, step: int, shard: int) -> int:
    parse_run(run)
    return h63("eval:%s:%d:%d" % (run, _nonneg(step, "step"), _nonneg(shard, "shard")))


def eval_request_seed(run: str, step: int, shard: int, pos: int) -> int:
    parse_run(run)
    return h63("eval:%s:%d:%d:%d" % (run, _nonneg(step, "step"), _nonneg(shard, "shard"),
                                     _nonneg(pos, "pos")))


def _nonneg(x, name: str) -> int:
    v = int(x)
    if v != x or v < 0:
        raise ValueError("%s must be a non-negative integer, got %r" % (name, x))
    return v


# ----------------------------------------------------------------------------------------------
# Files
# ----------------------------------------------------------------------------------------------

def sha256_file(path: str, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True).encode("ascii")).hexdigest()


def write_bytes_atomic(path: str, data: bytes) -> None:
    tmp = "%s.tmp.%s.%d" % (path, socket.gethostname(), os.getpid())
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_json_atomic(path: str, obj) -> None:
    write_bytes_atomic(path, (json.dumps(obj, sort_keys=True, indent=1) + "\n").encode("utf-8"))


def gz_jsonl_bytes(records: Sequence[dict]) -> bytes:
    """Deterministic gzip (mtime 0, no file name) of one JSON object per line."""
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", fileobj=buf, mode="wb", compresslevel=6, mtime=0) as g:
        for r in records:
            g.write((json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
                    .encode("utf-8"))
    return buf.getvalue()


def read_gz_jsonl(path: str) -> List[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_jsonl(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ----------------------------------------------------------------------------------------------
# Units and tokenisation
# ----------------------------------------------------------------------------------------------

def load_units(set_name: str, prompts_dir: str, verify_sha: bool = True) -> List[dict]:
    """Rows of the set's prompt file (file order); each has at least 'id' and 'prompt'."""
    spec = SETS[set_name]
    path = os.path.join(prompts_dir, spec.file)
    if verify_sha:
        got = sha256_file(path)
        if got != PROMPT_FILES[spec.file]:
            raise ProtocolError("%s: sha256 %s differs from the frozen %s"
                                % (path, got, PROMPT_FILES[spec.file]))
    rows = read_jsonl(path)
    if spec.limit is not None:
        rows = rows[:spec.limit]
    if verify_sha and len(rows) != spec.n_units:
        raise ProtocolError("%s: %d units, expected %d" % (set_name, len(rows), spec.n_units))
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ProtocolError("%s: duplicate unit ids" % set_name)
    for u in ids:
        check_label(u, "unit_id")
    return rows


def load_tokenizer(path: str, verify_sha: bool = True):
    """tokenizers.Tokenizer from tokenizer.json (or a directory holding one)."""
    from tokenizers import Tokenizer
    if os.path.isdir(path):
        path = os.path.join(path, "tokenizer.json")
    if verify_sha:
        got = sha256_file(path)
        if got != TOKENIZER_SHA256:
            raise ProtocolError("%s: sha256 %s differs from the frozen tokenizer %s"
                                % (path, got, TOKENIZER_SHA256))
    return Tokenizer.from_file(path)


def encode(tok, text: str) -> List[int]:
    return list(tok.encode(text, add_special_tokens=False).ids)


def encode_with_offsets(tok, text: str) -> Tuple[List[int], List[Tuple[int, int]]]:
    e = tok.encode(text, add_special_tokens=False)
    return list(e.ids), [tuple(o) for o in e.offsets]


def prompt_ids(tok, prompt: str) -> List[int]:
    """PREREG 3.3: [BOS] + encode(prompt) without special tokens."""
    ids = encode(tok, prompt)
    if BOS_ID in ids or EOS_ID in ids:
        raise ProtocolError("a prompt encodes to a special token")
    return [BOS_ID] + ids


def tokenize_units(tok, set_name: str, rows: Sequence[dict], check_max: bool = True
                   ) -> List[List[int]]:
    out = [prompt_ids(tok, r["prompt"]) for r in rows]
    spec = SETS[set_name]
    if check_max and spec.max_prompt_tokens is not None and len(rows) == spec.n_units:
        longest = max(len(x) for x in out)
        if longest != spec.max_prompt_tokens:
            raise ProtocolError("%s: longest prompt has %d tokens, the frozen count is %d"
                                % (set_name, longest, spec.max_prompt_tokens))
    if out and max(len(x) for x in out) + MAX_NEW > MAX_MODEL_LEN:
        raise ProtocolError("%s: a prompt + %d new tokens exceeds %d" % (set_name, MAX_NEW,
                                                                         MAX_MODEL_LEN))
    return out


# ----------------------------------------------------------------------------------------------
# Shard plan
# ----------------------------------------------------------------------------------------------

class Plan(NamedTuple):
    set_name: str
    n_samples: int
    budget: int
    shards: Tuple[Tuple[int, int], ...]      # [a, b) ranges of unit positions
    plan_id: str


def make_plan(set_name: str, unit_ids: Sequence[str], n_prompt_tokens: Sequence[int],
              n_samples: int, budget: int = DEFAULT_SHARD_TOKEN_BUDGET,
              cost_fn: Optional[Callable[[int, int], int]] = None) -> Plan:
    """Greedy contiguous blocks of whole units with estimated cost <= budget (a single unit above
    the budget forms its own shard)."""
    if n_samples <= 0 or budget <= 0:
        raise ValueError("n_samples and budget must be positive")
    if cost_fn is None:
        def cost_fn(n_tok, n):               # noqa: E306
            return n * MAX_NEW + n_tok
    shards = []
    a, acc = 0, 0
    for i, n_tok in enumerate(n_prompt_tokens):
        c = cost_fn(int(n_tok), n_samples)
        if i > a and acc + c > budget:
            shards.append((a, i))
            a, acc = i, 0
        acc += c
    if len(unit_ids) > a:
        shards.append((a, len(unit_ids)))
    pid = sha256_json({"v": READOUT_VERSION, "set": set_name, "n": n_samples, "budget": budget,
                       "units": [[u, int(t)] for u, t in zip(unit_ids, n_prompt_tokens)],
                       "shards": shards})
    return Plan(set_name, n_samples, budget, tuple(shards), pid)


class Request(NamedTuple):
    unit_id: str
    sample_index: int
    seed: int
    prompt_ids: Tuple[int, ...]
    temperature: float
    max_new: int = MAX_NEW


class Ctx(NamedTuple):
    """What identifies a stream of samples: mode + (base | run, step)."""
    mode: str                       # 'readout' | 'eval'
    base: Optional[str]
    run: Optional[str]
    step: Optional[int]

    def key(self) -> str:
        return ("readout/%s" % self.base) if self.mode == "readout" else \
            "eval/%s/step_%03d" % (self.run, self.step)

    def n_samples(self, set_name: str) -> int:
        spec = SETS[set_name]
        n = spec.n_readout if self.mode == "readout" else spec.n_eval
        if n is None:
            raise ProtocolError("set %s is not part of mode %s" % (set_name, self.mode))
        return n

    def sampler_seed(self, set_name: str) -> int:
        return readout_sampler_seed(self.base, set_name) if self.mode == "readout" else \
            eval_seed(self.run, self.step)


def make_ctx(mode: str, base: Optional[str] = None, run: Optional[str] = None,
             step: Optional[int] = None) -> Ctx:
    if mode == "readout":
        if run is not None or step is not None or base is None:
            raise ValueError("mode readout takes --base only")
        check_label(base, "base")
        if "__lr" in base:
            raise ValueError("a base label must not look like a run name: %r" % base)
        return Ctx("readout", base, None, None)
    if mode == "eval":
        if base is not None or run is None or step is None:
            raise ValueError("mode eval takes --run and --step only")
        parse_run(run)
        if step not in EVAL_STEPS:
            raise ValueError("step must be one of %s" % (EVAL_STEPS,))
        return Ctx("eval", None, run, int(step))
    raise ValueError("unknown mode %r" % (mode,))


def shard_requests(ctx: Ctx, plan: Plan, k: int, rows: Sequence[dict],
                   ids: Sequence[Sequence[int]]) -> List[Request]:
    a, b = plan.shards[k]
    spec = SETS[plan.set_name]
    out: List[Request] = []
    gk = EVAL_SHARD_BASE[plan.set_name] + k if ctx.mode == "eval" else None
    if gk is not None and k >= 10000:
        raise ProtocolError("more than 10,000 shards in an evaluation set")
    for u in range(a, b):
        for j in range(plan.n_samples):
            if ctx.mode == "readout":
                seed = readout_seed(ctx.base, plan.set_name, rows[u]["id"], j)
            else:
                seed = eval_request_seed(ctx.run, ctx.step, gk, len(out))
            out.append(Request(rows[u]["id"], j, seed, tuple(ids[u]), spec.temperature))
    return out


def package_versions(names: Sequence[str] = ENGINE_PACKAGES) -> Dict[str, Optional[str]]:
    """Installed versions from the distribution metadata (no import of the packages)."""
    try:
        from importlib import metadata
    except ImportError:                      # Python < 3.8
        return {n: None for n in names}
    out: Dict[str, Optional[str]] = {}
    for n in names:
        try:
            out[n] = metadata.version(n)
        except Exception:                    # noqa: BLE001  (PackageNotFoundError and friends)
            out[n] = None
    return out


def engine_block(mode: str, max_num_seqs: int = 256, tensor_parallel_size: int = 1,
                 gpu_name: Optional[str] = None, fake: bool = False,
                 versions: Optional[Dict[str, Optional[str]]] = None,
                 gpu_memory_utilization: float = DEFAULT_GPU_MEMORY_UTILIZATION) -> dict:
    """The `engine` part of the protocol record (R2 item 1, finding M1): every engine setting
    that can change a sampled token. Two shards of one stream always carry the same block."""
    if mode not in ENGINE_MODES:
        raise ValueError("engine mode must be one of %s, got %r" % (ENGINE_MODES, mode))
    if versions is None:
        versions = {n: None for n in ENGINE_PACKAGES} if fake else package_versions()
    return {"engine_mode": mode, "env": dict(ENGINE_ENV[mode]),
            "reduction": {"TORCHINDUCTOR_DETERMINISTIC": ENGINE_ENV[mode]["TORCHINDUCTOR_DETERMINISTIC"],
                          "inductor_compile_config": (dict(INDUCTOR_COMPILE_CONFIG[mode])
                                                      if INDUCTOR_COMPILE_CONFIG[mode] else None)},
            "versions": dict(versions), "max_num_seqs": int(max_num_seqs),
            # finding P4: it sizes the KV cache, hence the batch composition of a normal-mode engine
            "gpu_memory_utilization": float(gpu_memory_utilization),
            "enable_prefix_caching": ENABLE_PREFIX_CACHING,
            "attention_backend": ATTENTION_BACKEND,
            "tensor_parallel_size": int(tensor_parallel_size), "dtype": "bfloat16",
            "max_model_len": MAX_MODEL_LEN, "gpu_name": "fake" if fake else gpu_name,
            "fake": bool(fake)}


def protocol_record(ctx: Ctx, plan: Plan, skip_special_tokens: bool = True,
                    engine: Optional[dict] = None) -> dict:
    """What a stream is: sampling settings, seeds, the shard token budget (it fixes the plan and,
    in eval mode, the request seeds) and the engine block. `engine` None stands for the fake
    engine in the registered mode (tests, dry runs); a real engine always passes its block."""
    spec = SETS[plan.set_name]
    if engine is None:
        engine = engine_block(REGISTERED_ENGINE_MODE, fake=True)
    return {"readout_version": READOUT_VERSION, "seed_rule": SEED_RULE, "mode": ctx.mode,
            "base": ctx.base, "run": ctx.run, "step": ctx.step, "set": plan.set_name,
            "n_samples": plan.n_samples, "temperature": spec.temperature, "top_p": 1.0,
            "top_k": 0, "max_new_tokens": MAX_NEW, "stops": list(STOPS), "eos_id": EOS_ID,
            "bos_id": BOS_ID, "skip_special_tokens": bool(skip_special_tokens),
            "sampler_seed": str(ctx.sampler_seed(plan.set_name)),
            "shard_token_budget": int(plan.budget), "engine": engine}


def protocol_sha(protocol: dict, ignore_engine_keys: Sequence[str] = ()) -> str:
    """sha256 of a protocol record; with ignore_engine_keys those keys of its engine block are
    blanked first (plan-only on a host where the GPU product cannot be read)."""
    if not ignore_engine_keys:
        return sha256_json(protocol)
    p = json.loads(json.dumps(protocol))
    if isinstance(p.get("engine"), dict):
        for k in ignore_engine_keys:
            p["engine"][k] = None
    return sha256_json(p)


# ----------------------------------------------------------------------------------------------
# Output directories and markers
# ----------------------------------------------------------------------------------------------

def set_dir(out_root: str, ctx_key: str, set_name: str) -> str:
    return os.path.join(out_root, ctx_key, set_name)


def shard_names(k: int) -> Tuple[str, str]:
    return "shard_%04d.jsonl.gz" % k, "shard_%04d.done" % k


_DONE = re.compile(r"shard_(\d{4,})\.done")


def scan_done(sdir: str) -> Dict[int, List[dict]]:
    """{shard index: [marker, ...]} over every job directory of sdir (sorted by job directory).
    A marker whose data file is missing or has another size is ignored (and reported)."""
    out: Dict[int, List[dict]] = {}
    if not os.path.isdir(sdir):
        return out
    for job in sorted(os.listdir(sdir)):
        jd = os.path.join(sdir, job)
        if not os.path.isdir(jd):
            continue
        for fn in sorted(os.listdir(jd)):
            m = _DONE.fullmatch(fn)
            if m is None:
                continue
            k = int(m.group(1))
            try:
                with open(os.path.join(jd, fn), encoding="utf-8") as f:
                    mk = json.load(f)
            except (OSError, ValueError):
                log("unreadable marker ignored: %s" % os.path.join(jd, fn))
                continue
            data = os.path.join(jd, shard_names(k)[0])
            if not os.path.isfile(data) or os.path.getsize(data) != mk.get("bytes"):
                log("marker without matching data ignored: %s" % os.path.join(jd, fn))
                continue
            mk["_job_dir"] = jd
            mk["_data"] = data
            out.setdefault(k, []).append(mk)
    return out


def code_diff(marker_code: Optional[dict], code: Dict[str, str]) -> Dict[str, Optional[str]]:
    """{file: sha256 recorded in the marker} for every file whose sha256 differs from `code`
    (a file the marker does not list counts as different, with None)."""
    mk = marker_code if isinstance(marker_code, dict) else {}
    out: Dict[str, Optional[str]] = {}
    for f in sorted(set(mk) | set(code)):
        if mk.get(f) != code.get(f):
            out[f] = mk.get(f)
    return out


def todo_shards(sdir: str, plan: Plan, protocol: dict, model_fp: str,
                code: Optional[Dict[str, str]] = None, allow_code_change: Sequence[str] = (),
                ignore_engine_keys: Sequence[str] = ()) -> Tuple[List[int], int]:
    """Shards of the plan that no job directory has finished. Raises ProtocolError when a marker
    of this directory belongs to another plan, protocol or model, or (with `code`) was written by
    another code version (D-R4) -- unless every differing old sha256 is named in
    allow_code_change (engineering only; the caller logs it in its markers)."""
    done = scan_done(sdir)
    psha = protocol_sha(protocol, ignore_engine_keys)
    allow = set(a for a in allow_code_change if a)
    for k, mks in done.items():
        for mk in mks:
            if mk.get("plan_id") != plan.plan_id:
                raise ProtocolError("%s holds shards of another plan (%s); use the same "
                                    "--shard-token-budget or a new --out-root"
                                    % (mk["_job_dir"], mk.get("plan_id")))
            mk_sha = mk.get("protocol_sha256") if not ignore_engine_keys else \
                protocol_sha(mk.get("protocol") or {}, ignore_engine_keys)
            if mk_sha != psha:
                raise ProtocolError("%s holds shards of another protocol (sampling settings, "
                                    "shard budget or engine block, e.g. --engine-mode)"
                                    % mk["_job_dir"])
            if mk.get("model_fingerprint") != model_fp:
                raise ProtocolError("%s holds shards of another model (%s, now %s)"
                                    % (mk["_job_dir"], mk.get("model_fingerprint"), model_fp))
            if code is not None:
                diff = code_diff(mk.get("code_sha256"), code)
                if diff and not (allow and all(v in allow for v in diff.values())):
                    raise ProtocolError(
                        "%s holds shards written by another code version (%s); a stream has one "
                        "code version (engineering only: --allow-code-change <old sha256>)"
                        % (mk["_job_dir"], ", ".join("%s was %s, now %s" % (f, v, code.get(f))
                                                     for f, v in sorted(diff.items()))))
    todo = [k for k in range(len(plan.shards)) if k not in done]
    return todo, len(plan.shards) - len(todo)


def write_shard(job_dir: str, k: int, records: Sequence[dict], marker: dict) -> str:
    os.makedirs(job_dir, exist_ok=True)
    data_name, done_name = shard_names(k)
    blob = gz_jsonl_bytes(records)
    write_bytes_atomic(os.path.join(job_dir, data_name), blob)
    mk = dict(marker)
    mk.update({"shard": k, "n_records": len(records), "bytes": len(blob),
               "sha256": hashlib.sha256(blob).hexdigest()})
    write_json_atomic(os.path.join(job_dir, done_name), mk)
    return os.path.join(job_dir, done_name)


# ----------------------------------------------------------------------------------------------
# Model fingerprint, node-local caches
# ----------------------------------------------------------------------------------------------

def model_fingerprint(model_dir: str, require_bf16: bool = True) -> Tuple[str, dict]:
    """sha256 over config.json, the weight shards' names and sizes and (if present) the
    CONVERT.json of src/rp_f32_to_bf16.py. Weights are not re-hashed here (CONVERT.json holds
    their sha256)."""
    cfg_path = os.path.join(model_dir, "config.json")
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)
    dtype = cfg.get("dtype", cfg.get("torch_dtype"))
    if require_bf16 and dtype != "bfloat16":
        raise ProtocolError("%s: config dtype is %r, the reading engine needs the bf16 conversion"
                            % (model_dir, dtype))
    weights = sorted((fn, os.path.getsize(os.path.join(model_dir, fn)))
                     for fn in os.listdir(model_dir) if fn.endswith(".safetensors"))
    if not weights:
        raise ProtocolError("%s: no safetensors file" % model_dir)
    info = {"config_sha256": sha256_file(cfg_path), "weights": [list(w) for w in weights],
            "dtype": dtype}
    conv = os.path.join(model_dir, "CONVERT.json")
    if os.path.isfile(conv):
        info["convert_sha256"] = sha256_file(conv)
    elif require_bf16:
        # Without CONVERT.json the fingerprint holds only the config and the weight files' names
        # and sizes, which are identical for every save of one run (step 20 vs step 40): a wrong
        # --model would then pass the "another model" check of a stream. Every reading model is
        # an output of src/rp_f32_to_bf16.py, which writes CONVERT.json with the weights' sha256.
        raise ProtocolError("%s: no CONVERT.json (the reading engine takes outputs of "
                            "src/rp_f32_to_bf16.py only; its sha256 of the weights is what "
                            "identifies the model of a stream)" % model_dir)
    return sha256_json(info), info


# ----------------------------------------------------------------------------------------------
# Weight check, GPU identity and health (R2 items 3 and 4)
# ----------------------------------------------------------------------------------------------

def weight_check(model_dir: str) -> dict:
    """sha256 of every weight file as read on this node against the CONVERT.json record of
    src/rp_f32_to_bf16.py (`shards`: file, dst_sha256, dst_bytes). Raises ProtocolError on a
    mismatch, on a weight file without a record and on a recorded file that is missing."""
    conv_path = os.path.join(model_dir, "CONVERT.json")
    if not os.path.isfile(conv_path):
        raise ProtocolError("%s: no CONVERT.json, the weights cannot be checked" % model_dir)
    with open(conv_path, encoding="utf-8") as f:
        conv = json.load(f)
    rec = {}
    for e in conv.get("shards") or []:
        if isinstance(e, dict) and e.get("file"):
            rec[e["file"]] = e
    files = sorted(fn for fn in os.listdir(model_dir) if fn.endswith(".safetensors"))
    if not files:
        raise ProtocolError("%s: no safetensors file" % model_dir)
    gone = sorted(set(rec) - set(files))
    if gone:
        raise ProtocolError("%s: CONVERT.json records weight files that are missing: %s"
                            % (model_dir, ", ".join(gone)))
    t_all = time.time()
    res, bad = [], []
    for fn in files:
        e = rec.get(fn)
        if e is None or not e.get("dst_sha256"):
            raise ProtocolError("%s: CONVERT.json holds no sha256 record of %s (a conversion made "
                                "with --no-hash cannot be read)" % (model_dir, fn))
        p = os.path.join(model_dir, fn)
        t0 = time.time()
        got = sha256_file(p)
        size = os.path.getsize(p)
        ok = got == e["dst_sha256"] and e.get("dst_bytes") in (None, size)
        res.append({"file": fn, "sha256": got, "bytes": size, "ok": bool(ok),
                    "seconds": round(time.time() - t0, 2)})
        if not ok:
            bad.append("%s: sha256 %s, %d bytes; CONVERT.json records %s, %s bytes"
                       % (fn, got, size, e["dst_sha256"], e.get("dst_bytes")))
    out = {"files": res, "seconds": round(time.time() - t_all, 2),
           "convert_sha256": sha256_file(conv_path), "host": socket.gethostname()}
    if bad:
        log("weight check FAILED: %s" % json.dumps(out, sort_keys=True))
        raise ProtocolError("%s: weights as read on %s differ from CONVERT.json: %s"
                            % (model_dir, socket.gethostname(), "; ".join(bad)))
    return out


GPU_CORE_FIELDS = (
    "index", "uuid", "serial", "pci.bus_id", "name", "driver_version", "vbios_version",
    "ecc.errors.corrected.volatile.total", "ecc.errors.uncorrected.volatile.total",
    "ecc.errors.corrected.aggregate.total", "ecc.errors.uncorrected.aggregate.total",
    "retired_pages.single_bit_ecc.count", "retired_pages.double_bit.count",
    "retired_pages.pending", "temperature.gpu", "power.draw")
# asked one by one: the name of the throttle field changed between driver generations, and an
# unknown field makes nvidia-smi reject the whole query
GPU_OPTIONAL_FIELDS = ("clocks_throttle_reasons.active", "clocks_event_reasons.active")
GPU_REMAP_FIELDS = ("remapped_rows.correctable", "remapped_rows.uncorrectable",
                    "remapped_rows.pending", "remapped_rows.failure")


def _run_cmd(cmd: Sequence[str], timeout: float = 30.0) -> Tuple[int, str, str]:
    try:
        p = subprocess.run(list(cmd), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           universal_newlines=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except (OSError, subprocess.SubprocessError) as e:
        return 127, "", repr(e)


def _smi_query(runner, what: str, fields: Sequence[str], gpu: str) -> Tuple[Optional[List[str]], str]:
    rc, out, err = runner(["nvidia-smi", "--query-%s=%s" % (what, ",".join(fields)),
                           "--format=csv,noheader,nounits", "-i", str(gpu)])
    lines = [x for x in out.splitlines() if x.strip()]
    if rc != 0 or not lines:
        return None, ("rc=%d %s" % (rc, (err or out).strip()[:200]))
    vals = [v.strip() for v in lines[0].split(",")]
    if len(vals) != len(fields):
        return None, "unexpected output %r" % lines[0][:200]
    return vals, ""


def gpu_identity(gpu_ids: Sequence[str], runner: Optional[Callable] = None,
                 fake: bool = False) -> dict:
    """Identity and health counters of the GPUs an engine uses (nvidia-smi): uuid, serial,
    pci.bus_id, name, driver, vbios, volatile and aggregate ECC, retired pages, remapped rows,
    temperature, power, clock throttle reasons. A failing query is recorded under `errors`;
    this function never raises and never refuses."""
    block = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": socket.gethostname(),
             "gpus": []}
    if fake:
        for g in gpu_ids:
            block["gpus"].append({"id": str(g), "name": "fake", "fake": True,
                                  "uuid": os.environ.get("RP_FAKE_GPU_UUID") or "FAKE-GPU-%s" % g})
        return block
    runner = runner or _run_cmd
    for g in gpu_ids:
        d: dict = {"id": str(g), "errors": {}}
        vals, err = _smi_query(runner, "gpu", GPU_CORE_FIELDS, g)
        if vals is not None:
            d.update(zip(GPU_CORE_FIELDS, vals))
        else:                                # one unknown field rejects the query: ask one by one
            d["errors"]["core_query"] = err
            for fld in GPU_CORE_FIELDS:
                v, e = _smi_query(runner, "gpu", (fld,), g)
                if v is not None:
                    d[fld] = v[0]
                else:
                    d["errors"][fld] = e
        for fld in GPU_OPTIONAL_FIELDS:
            v, e = _smi_query(runner, "gpu", (fld,), g)
            if v is not None:
                d[fld] = v[0]
            else:
                d["errors"][fld] = e
        v, e = _smi_query(runner, "remapped-rows", GPU_REMAP_FIELDS, g)
        if v is not None:
            d["remapped_rows"] = dict(zip(GPU_REMAP_FIELDS, v))
        else:
            d["errors"]["remapped_rows"] = e
        if not d["errors"]:
            del d["errors"]
        block["gpus"].append(d)
    return block


def gpu_uuids(block: Optional[dict]) -> List[Optional[str]]:
    return [g.get("uuid") for g in (block or {}).get("gpus", [])]


def gpu_product(gpu_ids: Sequence[str], runner: Optional[Callable] = None
                ) -> Tuple[Optional[str], str]:
    """(product name shared by all the GPUs, '') or (None, why it could not be read)."""
    runner = runner or _run_cmd
    names = []
    for g in gpu_ids:
        v, e = _smi_query(runner, "gpu", ("name",), g)
        if v is None:
            return None, "nvidia-smi failed for GPU %s: %s" % (g, e)
        names.append(v[0])
    if len(set(names)) != 1:
        return None, "GPUs of different products in one job: %s" % sorted(set(names))
    return names[0], ""


# ----------------------------------------------------------------------------------------------
# Node-local caches, cleanup, single-writer lock
# ----------------------------------------------------------------------------------------------

_CLEANUP: List[str] = []
_CLEANUP_LEFT: List[str] = []                # directories a cleanup could not delete
_ENV_BEFORE: Dict[str, Optional[str]] = {}   # values of the variables setup_node_cache replaced
_LOCKS: List[Tuple[str, dict]] = []          # writer locks this process holds
_CACHE_VARS = (("vllm", "VLLM_CACHE_ROOT"), ("triton", "TRITON_CACHE_DIR"),
               ("inductor", "TORCHINDUCTOR_CACHE_DIR"), ("tmp", "TMPDIR"),
               ("rpc", "VLLM_RPC_BASE_PATH"))
_RPC_PATH_MAX = 60                           # + "/" + uuid4 (36) must stay below sun_path (108)


def _cleanup() -> None:
    """Delete the node caches of this process, give back every variable setup_node_cache
    replaced and release the writer locks. SIGTERM is ignored while this runs (finding m1: a
    second SIGTERM used to interrupt the deletion and leave the directory behind), and a
    directory leaves the stack only after its deletion was attempted to the end."""
    try:
        prev = signal.signal(signal.SIGTERM, signal.SIG_IGN)
    except ValueError:                       # not the main thread
        prev = None
    try:
        while _CLEANUP:
            d = _CLEANUP[-1]
            shutil.rmtree(d, ignore_errors=True)
            if os.path.lexists(d):
                shutil.rmtree(d, ignore_errors=True)       # once more (a file created meanwhile)
            if os.path.lexists(d):
                _CLEANUP_LEFT.append(d)
                log("node cache NOT removed: %s" % d)
            _CLEANUP.pop()
        if _ENV_BEFORE:
            for var, old in list(_ENV_BEFORE.items()):
                if old is None:
                    os.environ.pop(var, None)
                else:
                    os.environ[var] = old
            _ENV_BEFORE.clear()
            import tempfile
            tempfile.tempdir = None
        release_writer_locks()
    finally:
        if prev is not None:
            signal.signal(signal.SIGTERM, prev)


def node_cache_base(candidates: Sequence[str] = ("/tmp", "/dev/shm"),
                    min_free: int = NODE_CACHE_MIN_FREE,
                    free_fn: Optional[Callable[[str], int]] = None) -> str:
    """/tmp when it has >= 20 GB free, else /dev/shm (else the candidate with the most space)."""
    if free_fn is None:
        def free_fn(p):                      # noqa: E306
            return shutil.disk_usage(p).free
    best, best_free = None, -1
    for c in candidates:
        try:
            fr = free_fn(c)
        except OSError:
            continue
        if fr >= min_free:
            return c
        if fr > best_free:
            best, best_free = c, fr
    if best is None:
        raise ProtocolError("no node-local cache directory available")
    return best


def _safe_tag(tag: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", tag)


def setup_node_cache(tag: str, base: Optional[str] = None) -> str:
    """Per-job, per-process compile caches on the node (never on /public); removed at exit.
    TMPDIR points into the same directory: on a node whose /tmp is full (server46, engineering job
    599188: "/ 100%", 0 bytes free) the engine start otherwise dies in the C compiler that
    torch.compile / triton call ("error writing to /tmp/cc....s: No space left on device"), and
    Python's tempfile falls back to the working directory on /public. VLLM_RPC_BASE_PATH (the
    directory of vLLM's ZMQ ipc sockets, default tempfile.gettempdir()) goes there as well
    (finding F1: three sockets were left in the project root)."""
    import tempfile
    base = base or node_cache_base()
    d = os.path.join(base, "rp_readout_%s_%d" % (_safe_tag(tag), os.getpid()))
    for sub, var in _CACHE_VARS:
        p = os.path.join(d, sub)
        if var == "VLLM_RPC_BASE_PATH" and len(p) > _RPC_PATH_MAX:
            # a unix socket path is limited to 107 bytes: use a short sibling directory
            p = os.path.join(base, "rp_readout_rpc_%d" % os.getpid())
            _CLEANUP.append(p)
        os.makedirs(p, exist_ok=True)
        if var not in _ENV_BEFORE:
            _ENV_BEFORE[var] = os.environ.get(var)
        os.environ[var] = p
    tempfile.tempdir = None                  # forget a cached /tmp; children inherit TMPDIR
    _CLEANUP.append(d)
    atexit.register(_cleanup)
    return d


def setup_coord_dir(tag: str, base: Optional[str] = None) -> str:
    """Node-local directory through which the engines of one job exchange their pre-canaries and
    the parent's decision; removed by _cleanup. Changes no environment variable."""
    base = base or node_cache_base()
    d = os.path.join(base, "rp_readout_%s_coord_%d" % (_safe_tag(tag), os.getpid()))
    os.makedirs(d, exist_ok=True)
    _CLEANUP.append(d)
    atexit.register(_cleanup)
    return d


def _on_term(signum, frame):                 # SIGTERM (preemption, scancel): unwind and clean
    # one SIGTERM starts the unwinding; a duplicate (Slurm signalling the process directly and
    # the job wrapper forwarding it) must not interrupt the cleanup
    signal.signal(signum, signal.SIG_IGN)
    raise SystemExit(128 + signum)


SQUEUE_TERMINAL = frozenset(("BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED",
                             "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "REVOKED", "SPECIAL_EXIT",
                             "TIMEOUT"))
_SQUEUE_FALLBACK = "/opt/gridview/slurm/bin/squeue"


def squeue_state(slurm_job_id, squeue: Optional[str] = None,
                 runner: Optional[Callable] = None) -> Tuple[str, str]:
    """('active' | 'gone' | 'unknown', detail) for a SLURM job id. 'gone': squeue answers and
    shows the job neither pending nor running (no line, a terminal state, or "Invalid job id",
    which slurmctld returns once the record has been purged). 'unknown': squeue could not be
    asked -- never a licence to take a lock over."""
    if slurm_job_id is None or not re.fullmatch(r"\d+(_\d+)?", str(slurm_job_id)):
        return "unknown", "no SLURM job id in the lock (%r)" % (slurm_job_id,)
    exe = squeue or os.environ.get("RP_SQUEUE") or shutil.which("squeue") or \
        (_SQUEUE_FALLBACK if os.path.exists(_SQUEUE_FALLBACK) else None)
    if not exe:
        return "unknown", "no squeue on this host"
    cmd = [exe, "-h", "-j", str(slurm_job_id), "-o", "%T"]
    rc, out, err = runner(cmd) if runner is not None else _run_cmd(cmd, 60.0)
    states = out.split()
    if rc != 0:
        if "Invalid job id" in err:
            return "gone", "squeue: Invalid job id specified (record purged)"
        return "unknown", "squeue rc=%d: %s" % (rc, err.strip()[:200])
    if not states:
        return "gone", "squeue lists no such job"
    if all(s in SQUEUE_TERMINAL for s in states):
        return "gone", "squeue state %s" % ",".join(states)
    return "active", "squeue state %s" % ",".join(states)


def _read_lock_raw(path: str) -> Tuple[Optional[dict], bytes]:
    """(content, bytes as read). (None, b"") when there is no lock; ({}, bytes) when the file is
    not a JSON object after three tries (a creator on a file system without hard links may be
    between its O_EXCL and its write)."""
    raw = b""
    for _ in range(3):
        try:
            with open(path, "rb") as f:
                raw = f.read()
            d = json.loads(raw.decode("utf-8"))
            if isinstance(d, dict):
                return d, raw
        except FileNotFoundError:
            return None, b""
        except (OSError, ValueError):
            pass
        time.sleep(0.5)
    return {}, raw


def _read_lock(path: str) -> Optional[dict]:
    return _read_lock_raw(path)[0]


def _create_lock(path: str, me: dict) -> bool:
    """Create the lock file WITH its content in one atomic step; False when the name exists.
    The content is written to a unique temporary file (O_CREAT|O_EXCL) of the same directory and
    hard-linked to the lock name: link() fails when the name exists, and a reader never sees an
    empty lock (review finding C5: an empty lock could not be taken over by anyone). Where hard
    links are not available the lock is created with O_CREAT|O_EXCL and removed again if its
    content could not be written."""
    data = (json.dumps(me, sort_keys=True) + "\n").encode("utf-8")
    tmp = "%s.new.%s.%d.%d" % (path, socket.gethostname(), os.getpid(), time.time_ns())
    linked: Optional[bool] = None
    try:
        fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        try:
            os.write(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)
        try:
            os.link(tmp, path)
            linked = True
        except FileExistsError:
            linked = False
        except OSError as e:
            try:                             # a link whose reply was lost still made the link
                linked = True if os.stat(tmp).st_nlink == 2 else None
            except OSError:
                linked = None
            if linked is None:
                log("writer lock: no hard link on this file system (%r); using O_EXCL" % (e,))
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
    if linked is not None:
        return linked
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False
    complete = False
    try:
        os.write(fd, data)
        os.fsync(fd)
        complete = True
    finally:
        os.close(fd)
        if not complete:
            try:
                os.remove(path)
            except OSError:
                pass
    return True


def _hold_lock(path: str, me: dict) -> bool:
    """_create_lock, with the lock registered for release BEFORE it exists (a SIGTERM between the
    creation and the registration would otherwise leave it behind)."""
    _LOCKS.append((path, me))
    ok = False
    try:
        ok = _create_lock(path, me)
    finally:
        if not ok:
            try:
                _LOCKS.remove((path, me))
            except ValueError:
                pass
    return ok


def acquire_writer_lock(sdir: str, job_id: str, engineering: bool = False,
                        break_stale_lock: Optional[str] = None,
                        squeue: Optional[str] = None) -> dict:
    """Single writer per set directory (D-R4): <sdir>/WRITER.lock, created exclusively together
    with its content (job id, SLURM job id, host, pid, time; /public has no flock). An existing
    lock is taken over only when its job id equals ours (a SLURM requeue keeps the id) or when
    squeue shows its job neither pending nor running. A lock that cannot be checked refuses,
    unless the run is engineering and --break-stale-lock names the lock's job id (or
    "unreadable" for a lock that is not JSON).

    The take-over itself (review finding C1): asking squeue takes up to seconds, and a rename
    moves whatever file is at the lock name at that moment -- possibly the valid lock of a job
    that completed its own take-over meanwhile. So the step "the lock is still the one judged
    stale -> move it aside -> create ours" runs under an exclusive marker file
    (WRITER.lock.takeover, O_CREAT|O_EXCL), and the lock is read again under that marker; if its
    bytes changed, the judgement starts over on the new content. A marker left behind by a
    killed process makes every later take-over refuse after a few seconds (see the errata of
    RUNBOOK_R.md for the manual remedy).

    Returns the lock content (logged in the markers); released by release_writer_locks() /
    _cleanup()."""
    os.makedirs(sdir, exist_ok=True)
    path = os.path.join(sdir, LOCK_NAME)
    mutex = path + LOCK_TAKEOVER_SUFFIX
    me = {"job_id": job_id, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
          "slurm_restart_count": os.environ.get("SLURM_RESTART_COUNT"),
          "host": socket.gethostname(), "pid": os.getpid(),
          "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "taken_over_from": None}
    busy = False
    for _attempt in range(8):
        me["taken_over_from"] = None
        if _hold_lock(path, me):
            return me
        old, raw = _read_lock_raw(path)
        if old is None:
            continue                         # released meanwhile: try to create it again
        old_job = old.get("job_id")
        if not old:
            if engineering and break_stale_lock == LOCK_UNREADABLE:
                why = "--break-stale-lock %s (engineering; the lock is not JSON)" % LOCK_UNREADABLE
            else:
                raise ProtocolError("%s: is empty or not JSON, so the job that holds it cannot be "
                                    "checked; refusing to write the stream (remedy: RUNBOOK_R.md, "
                                    "errata of R2, 'unreadable WRITER.lock')" % path)
        elif old_job is not None and old_job == job_id:
            why = "same job id (requeue or restart of %s)" % job_id
        else:
            state, detail = squeue_state(old.get("slurm_job_id"), squeue)
            if state == "gone":
                why = "job of the lock is neither pending nor running (%s)" % detail
            elif state == "active":
                raise ProtocolError("%s: the stream is being written by job %s (%s on %s, "
                                    "pid %s, since %s)"
                                    % (path, old_job, detail, old.get("host"), old.get("pid"),
                                       old.get("time")))
            elif engineering and break_stale_lock is not None and \
                    break_stale_lock == old_job:
                why = "--break-stale-lock %s (engineering; %s)" % (break_stale_lock, detail)
            else:
                raise ProtocolError("%s: held by job %s and its state cannot be checked (%s); "
                                    "refusing to write the stream"
                                    % (path, old_job, detail))
        # ---- the take-over step, one contender at a time
        try:
            mfd = os.open(mutex, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            busy = True
            time.sleep(1.0)                  # another take-over is under way: judge again after it
            continue
        got = False
        try:
            try:
                os.write(mfd, ("%s %s %d %s\n" % (job_id, socket.gethostname(), os.getpid(),
                                                  me["time"])).encode("utf-8"))
            finally:
                os.close(mfd)
            try:
                with open(path, "rb") as f:
                    cur = f.read()
            except FileNotFoundError:
                continue                     # released meanwhile
            if cur != raw:
                log("writer lock %s changed hands while the job of its previous holder %s was "
                    "being checked; judging the new lock" % (path, old_job))
                continue
            aside = "%s.stale.%s.%d" % (path, _safe_tag(str(old_job)), time.time_ns())
            os.rename(path, aside)
            me["taken_over_from"] = {"job_id": old_job, "slurm_job_id": old.get("slurm_job_id"),
                                     "host": old.get("host"), "pid": old.get("pid"),
                                     "time": old.get("time"), "why": why,
                                     "moved_to": os.path.basename(aside)}
            got = _hold_lock(path, me)       # False: a first-time creator slipped into the gap
        finally:
            try:
                os.remove(mutex)
            except OSError:
                pass
        if got:
            log("writer lock %s taken over from job %s: %s" % (path, old_job, why))
            return me
    raise ProtocolError("%s: could not be acquired%s" % (
        path, (" (the take-over marker %s stayed in place: another job is taking the lock over, "
               "or a killed process left the marker behind)" % mutex) if busy else ""))


def release_writer_locks() -> None:
    while _LOCKS:
        path, me = _LOCKS[-1]
        try:
            cur = _read_lock(path)
            if cur and all(cur.get(k) == me.get(k) for k in ("job_id", "host", "pid", "time")):
                os.remove(path)
        except OSError as e:
            log("writer lock %s not released: %r" % (path, e))
        _LOCKS.pop()


# ----------------------------------------------------------------------------------------------
# Engines
# ----------------------------------------------------------------------------------------------

def engine_env(mode: str = REGISTERED_ENGINE_MODE) -> Dict[str, str]:
    """Environment every vLLM engine of the reading package starts with (call before importing
    vllm / torch). Sets, explicitly and never inherited (finding M1):
      VLLM_USE_FLASHINFER_SAMPLER=0  vLLM 0.24 warms up its FlashInfer top-k/top-p sampler at
          engine start; that JIT-builds a CUDA module with `ninja`, which is not on a job's PATH
          (engineering job 599075). A request with an explicit seed never uses that sampler
          (vllm/v1/worker/gpu/sample/sampler.py: any_explicit_seed -> gumbel_sample), and every
          request of this package carries one, so the switch changes nothing that is computed.
      VLLM_BATCH_INVARIANT=1|0       the engine mode (D-R1).
      TORCHINDUCTOR_DETERMINISTIC=1|0  Inductor's deterministic mode: one Triton config per
          reduction kernel, no timing-based choice (finding BI-3; ops/v11/R2_WORKLOG.md).
    Removes every other variable with a prefix of ENGINE_ENV_PREFIXES (VLLM_*, TORCHINDUCTOR_*,
    CUBLAS*, TORCHDYNAMO_*, TORCH_COMPILE_*, TRITON_*) or a name of ENGINE_ENV_EXACT that is not
    in ENGINE_ENV_KEEP (sbatch propagates the submitting shell's environment), logs the names it
    removed and returns the resulting set."""
    if mode not in ENGINE_MODES:
        raise ValueError("engine mode must be one of %s, got %r" % (ENGINE_MODES, mode))
    want = ENGINE_ENV[mode]
    removed = []
    for k in sorted(os.environ):
        if _engine_var(k) and k not in ENGINE_ENV_KEEP and k not in want:
            del os.environ[k]
            removed.append(k)
    replaced = sorted(k for k, v in want.items() if k in os.environ and os.environ[k] != v)
    os.environ.update(want)
    res = {k: os.environ[k] for k in sorted(os.environ) if _engine_var(k)}
    log("engine env, mode %s: %s; inherited values replaced: %s; inherited variables removed: %s"
        % (mode, json.dumps(res, sort_keys=True), replaced or "none", removed or "none"))
    return res


def _engine_var(name: str) -> bool:
    return name.startswith(ENGINE_ENV_PREFIXES) or name in ENGINE_ENV_EXACT


def engine_env_assert(mode: str) -> None:
    """After an engine was built: the variables of the mode still hold the values the protocol
    record states (an import or a plugin that rewrote one would make the record untrue), and no
    removed switch came back with a value."""
    bad = {k: os.environ.get(k) for k, v in ENGINE_ENV[mode].items() if os.environ.get(k) != v}
    for k in ("TORCH_COMPILE_DISABLE", "TORCHDYNAMO_DISABLE") + ENGINE_ENV_EXACT:
        if os.environ.get(k) not in (None, "", "0"):
            bad[k] = os.environ.get(k)
    if bad:
        raise ProtocolError("engine environment differs from the protocol record of mode %s "
                            "after the engine start: %s" % (mode, json.dumps(bad, sort_keys=True)))


def engine_llm_kwargs(mode: str) -> dict:
    """LLM(...) arguments that are part of the engine block (shared with rp_nll_ms.VllmScorer)."""
    kw: dict = {"attention_config": {"backend": ATTENTION_BACKEND}}
    icc = INDUCTOR_COMPILE_CONFIG[mode]
    if icc is not None:
        kw["compilation_config"] = {"inductor_compile_config": dict(icc)}
    return kw


class VllmEngine(object):
    """One vLLM engine on the GPUs visible to this process."""

    def __init__(self, model_dir: str, tensor_parallel_size: int = 1,
                 gpu_memory_utilization: float = 0.90, max_num_seqs: int = 256,
                 skip_special_tokens: bool = True, seed: int = 0,
                 mode: str = REGISTERED_ENGINE_MODE):
        self.mode = mode
        self.env = engine_env(mode)
        from vllm import LLM, SamplingParams
        from vllm.inputs import TokensPrompt
        from vllm.sampling_params import RequestOutputKind
        self._SP, self._TP, self._kind = SamplingParams, TokensPrompt, RequestOutputKind.FINAL_ONLY
        self.skip_special_tokens = skip_special_tokens
        self.llm = LLM(model=model_dir, tokenizer=model_dir, dtype="bfloat16", seed=seed,
                       tensor_parallel_size=tensor_parallel_size,
                       gpu_memory_utilization=gpu_memory_utilization,
                       max_model_len=MAX_MODEL_LEN, max_num_seqs=max_num_seqs,
                       enable_prefix_caching=ENABLE_PREFIX_CACHING, trust_remote_code=False,
                       **engine_llm_kwargs(mode))
        engine_env_assert(mode)

    def sampling_params(self, seed: int, temperature: float, max_new: int = MAX_NEW):
        return self._SP(n=1, temperature=temperature, top_p=1.0, top_k=0, max_tokens=max_new,
                        seed=seed, stop=list(STOPS), stop_token_ids=[EOS_ID],
                        include_stop_str_in_output=False,
                        skip_special_tokens=self.skip_special_tokens, detokenize=True,
                        output_kind=self._kind)

    def generate(self, requests: Sequence[Request]) -> List[dict]:
        prompts = [self._TP(prompt_token_ids=list(r.prompt_ids)) for r in requests]
        params = [self.sampling_params(r.seed, r.temperature, r.max_new) for r in requests]
        outs = self.llm.generate(prompts, params, use_tqdm=False)
        if len(outs) != len(requests):
            raise ProtocolError("engine returned %d outputs for %d requests"
                                % (len(outs), len(requests)))
        res = []
        for r, o in zip(requests, outs):
            if o.prompt_token_ids is not None and tuple(o.prompt_token_ids) != r.prompt_ids:
                raise ProtocolError("engine changed the prompt ids of %s" % r.unit_id)
            if len(o.outputs) != 1:
                raise ProtocolError("engine returned %d completions" % len(o.outputs))
            c = o.outputs[0]
            ids = [int(t) for t in c.token_ids]
            check_stop_token(ids, c.finish_reason, c.stop_reason, r.unit_id)
            res.append({"token_ids": ids, "text": c.text,
                        "finish_reason": c.finish_reason, "stop_reason": c.stop_reason})
        return res


def check_stop_token(ids: Sequence[int], finish_reason, stop_reason, what: str = "") -> None:
    """Real engine only. vLLM 0.24 ends a request with finish_reason 'stop' and stop_reason None
    when the last token is the TOKENIZER's eos (tokenizer_config.json, a file the tokenizer.json
    sha256 does not cover), and with stop_reason = token id for a stop_token_ids hit; the stop
    token stays in token_ids. The protocol's only stop token is EOS 128001: anything else means
    the model directory carries another eos and the stream would end at the wrong token."""
    if finish_reason != "stop" or isinstance(stop_reason, str):
        return
    if stop_reason is not None and stop_reason != EOS_ID:
        raise ProtocolError("stop token %r is not EOS %d (%s)" % (stop_reason, EOS_ID, what))
    if not ids or ids[-1] != EOS_ID:
        raise ProtocolError("a request stopped on token %r, not on EOS %d (%s): check the eos "
                            "token of the model directory's tokenizer_config.json"
                            % (ids[-1] if ids else None, EOS_ID, what))


class FakeEngine(object):
    """Deterministic stand-in (tests, dry runs): the text is a function of the request seed only.
    `variant` != 0 stands for a deviating engine (another arithmetic): every text changes."""
    synthetic = True

    def __init__(self, text_fn: Optional[Callable[[Request], str]] = None, variant: int = 0):
        self.text_fn = text_fn
        self.variant = variant
        self.calls = 0
        self.n_requests = 0

    def generate(self, requests: Sequence[Request]) -> List[dict]:
        self.calls += 1
        self.n_requests += len(requests)
        out = []
        for r in requests:
            text = self.text_fn(r) if self.text_fn else " fake %d\n#### %d" % (r.seed % 97,
                                                                              r.seed % 7)
            if self.variant:
                text = " v%d%s" % (self.variant, text)
            out.append({"token_ids": [int(b) for b in text.encode("utf-8")][:r.max_new],
                        "text": text, "finish_reason": "stop", "stop_reason": None})
        return out


def make_record(r: Request, o: dict) -> dict:
    """Engine output -> stored record; checks what the protocol guarantees."""
    sr = o.get("stop_reason")
    stop_str = sr if isinstance(sr, str) else None
    stop_token = int(sr) if isinstance(sr, int) and not isinstance(sr, bool) else None
    fin = o.get("finish_reason")
    if fin not in ("stop", "length"):
        raise ProtocolError("unexpected finish_reason %r (%s, %d)" % (fin, r.unit_id,
                                                                      r.sample_index))
    if stop_str is not None and stop_str not in STOPS:
        raise ProtocolError("unknown stop string %r" % (stop_str,))
    text = o["text"]
    if any(s in text for s in STOPS):
        raise ProtocolError("a stop string survived in the text of (%s, %d)"
                            % (r.unit_id, r.sample_index))
    ids = list(o["token_ids"])
    if len(ids) > MAX_NEW:
        raise ProtocolError("%d new tokens > %d" % (len(ids), MAX_NEW))
    if fin == "stop" and stop_str is None and stop_token is None:
        stop_token = EOS_ID
    return {"unit_id": r.unit_id, "sample_index": r.sample_index, "seed": r.seed,
            "token_ids": ids, "text": text, "finish_reason": fin, "stop_str": stop_str,
            "stop_token": stop_token, "n_prompt_tokens": len(r.prompt_ids)}


# ----------------------------------------------------------------------------------------------
# Canary (D-R2)
# ----------------------------------------------------------------------------------------------

def code_sha256() -> Dict[str, str]:
    return {os.path.basename(__file__): sha256_file(os.path.abspath(__file__))}


def canary_requests(model_fp: str, rows: Sequence[dict], ids: Sequence[Sequence[int]]
                    ) -> List[Request]:
    """First 32 units x 4 canary seeds, T = 1.0, <= 64 new tokens."""
    out: List[Request] = []
    for u in range(min(CANARY_UNITS, len(rows))):
        uid = rows[u]["id"]
        for k in range(CANARY_PER_UNIT):
            out.append(Request(uid, k, h63("canary:%s:%s:%d" % (model_fp, uid, k)),
                               tuple(ids[u]), CANARY_TEMPERATURE, CANARY_MAX_NEW))
    if not out or len({q.seed for q in out}) != len(out):
        raise ProtocolError("canary: no unit, or duplicate canary seeds")
    return out


def canary_key(set_name: str, reqs: Sequence[Request]) -> str:
    """Identifies WHAT was asked (set, units, seeds, prompt ids, spec): two canaries are
    comparable only under one key and one engine block."""
    return sha256_json({"v": CANARY_VERSION, "set": set_name, "max_new": CANARY_MAX_NEW,
                        "temperature": CANARY_TEMPERATURE, "stops": list(STOPS),
                        "requests": [[q.unit_id, q.sample_index, str(q.seed), list(q.prompt_ids)]
                                     for q in reqs]})


def canary_dir(out_root: str) -> str:
    return os.path.join(out_root, "canary")


def registry_path(out_root: str, model_fp: str) -> str:
    return os.path.join(canary_dir(out_root), "%s.jsonl" % model_fp)


_RID_N = [0]


def registry_append(path: str, rec: dict) -> None:
    """One line per record, O_APPEND, a single write (records are never rewritten). Every record
    gets a unique id `rid`; after the write the file is read back, and a record whose line is
    not found intact (a lost or torn append: jobs on several nodes append to one file on /public,
    whose cross-client O_APPEND behaviour is not known -- review finding C7) is appended again,
    at most twice, then behind a newline (so that a torn line of another writer that lacks its
    newline cannot swallow this record). Readers tolerate the resulting duplicates (same rid)
    and empty lines. Raises ProtocolError if the record cannot be read back at all."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not rec.get("rid"):
        _RID_N[0] += 1
        rec["rid"] = "%s:%d:%d:%d" % (socket.gethostname().split(".")[0], os.getpid(),
                                      time.time_ns(), _RID_N[0])
    line = (json.dumps({k: v for k, v in rec.items() if not k.startswith("_")},
                       sort_keys=True) + "\n").encode("utf-8")
    for attempt in range(3):
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, line if attempt == 0 else b"\n" + line)
            os.fsync(fd)
        finally:
            os.close(fd)
        try:
            with open(path, "rb") as f:
                data = f.read()
            if data.startswith(line) or (b"\n" + line) in data:
                return                       # the record is there as a line of its own
        except OSError:
            pass
        log("canary registry %s: record %s not read back after its append (attempt %d)"
            % (path, rec["rid"], attempt + 1))
    raise ProtocolError("%s: a canary record could not be appended and read back" % path)


def registry_read(path: str) -> List[dict]:
    out: List[dict] = []
    if not os.path.isfile(path):
        return out
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except ValueError:
                log("canary registry %s: line %d is not JSON (ignored)" % (path, n))
                continue
            if isinstance(d, dict):
                out.append(d)
    return out


def registry_revoked(recs: Sequence[dict]) -> Dict[str, dict]:
    """{rid of a revoked reference: its revoke record} (review finding C8)."""
    return {r["reference_rid"]: r for r in recs
            if r.get("kind") == "revoke" and r.get("reference_rid")}


def registry_reference(recs: Sequence[dict], engine_sha: str, ckey: str) -> Optional[dict]:
    """The FIRST reference of the registry for this engine block and canary key that has not
    been revoked."""
    revoked = registry_revoked(recs)
    for r in recs:
        if r.get("kind") == "reference" and r.get("engine_sha256") == engine_sha \
                and r.get("canary_key") == ckey and r.get("rid") not in revoked:
            return r
    return None


def registry_revoke(out_root: str, model_fp: str, reference_rid: str, reason: str) -> dict:
    """Append a "revoke" record for one reference (the registry stays append-only). After it,
    registry_reference skips that reference -- the next agreeing pair of engines establishes a
    new one -- and the aggregator counts no shard whose pre-canary decision rests on it."""
    if not reason or not reason.strip():
        raise ProtocolError("a revocation needs a reason")
    path = registry_path(out_root, model_fp)
    recs = registry_read(path)
    refs = [r for r in recs if r.get("kind") == "reference" and r.get("rid") == reference_rid]
    if not refs:
        raise ProtocolError("%s holds no reference with rid %r" % (path, reference_rid))
    if reference_rid in registry_revoked(recs):
        raise ProtocolError("reference %r of %s is already revoked" % (reference_rid, path))
    rec = {"kind": "revoke", "v": CANARY_VERSION, "reference_rid": reference_rid,
           "reference_job": refs[0].get("job"), "reference_hash": refs[0].get("hash"),
           "engine_sha256": refs[0].get("engine_sha256"), "canary_key": refs[0].get("canary_key"),
           "reason": reason.strip(), "host": socket.gethostname(),
           "user": os.environ.get("USER"), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
           "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "epoch": round(time.time(), 3)}
    registry_append(path, rec)
    log("canary reference %s of %s revoked: %s" % (reference_rid, path, rec["reason"]))
    return rec


def canary_identical(a: Sequence[Sequence], b: Sequence[Sequence]) -> int:
    """Number of requests with identical token ids; the two lists must ask the same requests."""
    if len(a) != len(b) or any(tuple(x[:3]) != tuple(y[:3]) for x, y in zip(a, b)):
        raise ProtocolError("canary: the two draws do not hold the same requests")
    return sum(1 for x, y in zip(a, b) if list(x[3]) == list(y[3]))


def canary_agree(mode: str, hash_a: str, tok_a, hash_b: str, tok_b, min_identical: int = 0
                 ) -> Tuple[bool, dict]:
    """bi: identical sha256 (the gate). normal: RECORD-ONLY (D-P1) -- the number of requests with
    identical token ids is counted and returned, and the answer is always True: no count ends a
    job. `min_identical` is ignored (kept in the signature for the callers of rp-readout-1.1)."""
    n = canary_identical(tok_a, tok_b) if tok_a is not None and tok_b is not None else None
    if mode == "bi":
        return hash_a == hash_b, {"equal_hash": hash_a == hash_b, "identical": n, "gate": "exact"}
    if mode != "normal":
        raise ProtocolError("canary: unknown engine mode %r" % (mode,))
    if n is None:
        raise ProtocolError("canary: token ids needed for the normal-mode comparison")
    return True, {"equal_hash": hash_a == hash_b, "identical": n, "n_requests": len(tok_a),
                  "gate": "record_only"}


def _tokens_load(out_root: str, rel: str, sha: Optional[str]) -> list:
    p = os.path.join(canary_dir(out_root), rel)
    if sha is not None and sha256_file(p) != sha:
        raise ProtocolError("%s: sha256 differs from its registry record" % p)
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def canary_measure(engine, reqs: Sequence[Request], phase: str, info: dict, out_root: str,
                   pre: Optional[dict] = None, min_identical: int = NORMAL_CANARY_MIN_IDENTICAL,
                   extra: Optional[dict] = None) -> dict:
    """Draw the canary on one engine, store its token ids and append its record to the registry.
    `info`: the engine's constant fields (engine_id, job, worker, host, pid, gpu, mode, ...).
    With `pre` (the engine's pre-canary) the record carries the comparison and its status."""
    t0 = time.time()
    outs = engine.generate(reqs)
    dt = time.time() - t0
    if len(outs) != len(reqs):
        raise ProtocolError("canary: %d outputs for %d requests" % (len(outs), len(reqs)))
    tokens = [[q.unit_id, q.sample_index, q.seed, [int(t) for t in o["token_ids"]]]
              for q, o in zip(reqs, outs)]
    if any(len(t[3]) > CANARY_MAX_NEW for t in tokens):
        raise ProtocolError("canary: more than %d new tokens" % CANARY_MAX_NEW)
    rec = dict(info)
    rec.update({"kind": "engine", "v": CANARY_VERSION, "phase": phase,
                "hash": sha256_json(tokens), "n_requests": len(reqs),
                "new_tokens": sum(len(t[3]) for t in tokens), "seconds": round(dt, 2),
                "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "epoch": round(time.time(), 3)})
    rel = os.path.join("tokens", info["model_fingerprint"], "%s_%s_%d.json"
                       % (_safe_tag(info["engine_id"]), phase, time.time_ns()))
    path = os.path.join(canary_dir(out_root), rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_json_atomic(path, tokens)
    rec["tokens_file"], rec["tokens_sha256"] = rel, sha256_file(path)
    if pre is not None:
        ok, det = canary_agree(info["mode"], pre["hash"], pre["_tokens"], rec["hash"], tokens,
                               min_identical)
        # bi: pass / fail on exact identity. normal: "record_only", whatever the count (D-P1)
        rec.update({"pre_hash": pre["hash"], "equals_pre": pre["hash"] == rec["hash"],
                    "identical_to_pre": det["identical"], "gate": CANARY_GATE[info["mode"]],
                    "status": ("pass" if ok else "fail") if info["mode"] == "bi" else "record_only"})
    if extra:
        rec.update(extra)
    registry_append(registry_path(out_root, info["model_fingerprint"]), rec)
    log("canary %s of %s: hash %s, %d requests, %d new tokens, %.1f s%s"
        % (phase, info["engine_id"], rec["hash"][:16], len(reqs), rec["new_tokens"], dt,
           "" if pre is None else ", post-vs-pre %s (%d identical)"
           % (rec["status"], rec["identical_to_pre"])))
    rec["_tokens"] = tokens
    return rec


def decide_pre(out_root: str, model_fp: str, mode: str, pres: Sequence[dict],
               min_identical: int, job_id: str, canary_only: bool = False,
               require_distinct_gpus: bool = False) -> Tuple[bool, dict]:
    """The check every engine must pass before it writes a shard: the pre-canaries of the job's
    engines agree pairwise and agree with the registry's reference for this engine block and
    canary key, if there is one. Without a reference, agreeing engines on >= 2 GPU UUIDs
    establish it. With require_distinct_gpus (every registered run) the decision fails, with
    refusal = "gpu_identity", unless there are >= 2 engines and all their GPU UUIDs are readable
    and pairwise different (review finding C3: two engines on one card are not a paired check).
    Appends the decision (and a new reference) to the registry. Returns (ok, decision record)."""
    path = registry_path(out_root, model_fp)
    dec = {"kind": "decision", "v": CANARY_VERSION, "job": job_id, "mode": mode,
           "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "epoch": round(time.time(), 3),
           "engines": [p["engine_id"] for p in pres], "hashes": [p["hash"] for p in pres],
           "gpu_uuids": [p.get("gpu_uuids") for p in pres], "n_engines": len(pres),
           "engine_sha256": pres[0]["engine_sha256"], "canary_key": pres[0]["canary_key"],
           "min_identical": None, "gate": CANARY_GATE[mode],
           "canary_only": bool(canary_only), "pairwise": [], "reference": "none",
           "reference_rid": None, "refusal": None, "result": "pass", "reason": ""}
    ok = True
    flat = [u for p in pres for u in (p.get("gpu_uuids") or [None])]
    dec["distinct_gpus"] = bool(len(pres) >= 2 and all(flat) and len(set(flat)) == len(flat))
    if require_distinct_gpus and not dec["distinct_gpus"]:
        ok, dec["refusal"] = False, "gpu_identity"
        dec["reason"] = ("a registered run needs >= 2 engines on pairwise different, readable "
                         "GPU UUIDs; got %s" % (dec["gpu_uuids"],))
    if ok and any(p["engine_sha256"] != dec["engine_sha256"]
                  or p["canary_key"] != dec["canary_key"] or p.get("mode") != mode for p in pres):
        ok, dec["reason"] = False, "the engines of the job differ in engine block, mode or canary key"
    if ok:
        for i in range(len(pres)):
            for j in range(i + 1, len(pres)):
                agree, det = canary_agree(mode, pres[i]["hash"], pres[i]["_tokens"],
                                          pres[j]["hash"], pres[j]["_tokens"], min_identical)
                dec["pairwise"].append(dict(det, a=pres[i]["engine_id"], b=pres[j]["engine_id"],
                                            agree=bool(agree)))
                if not agree:
                    ok, dec["reason"] = False, "the pre-canaries of the job's engines disagree"

    def against(ref: dict) -> bool:
        ref_tok = None
        if mode != "bi" or ref.get("hash") is None:
            ref_tok = _tokens_load(out_root, ref["tokens_file"], ref.get("tokens_sha256"))
        good = True
        dec["vs_reference"] = []
        for p in pres:
            agree, det = canary_agree(mode, p["hash"], p["_tokens"] if ref_tok is not None else None,
                                      ref.get("hash"), ref_tok, min_identical)
            dec["vs_reference"].append(dict(det, engine=p["engine_id"], agree=bool(agree)))
            good = good and agree
        dec["reference_established_by"] = ref.get("established_by")
        dec["reference_rid"] = ref.get("rid")
        return good

    if ok:
        recs0 = registry_read(path)
        ref = registry_reference(recs0, dec["engine_sha256"], dec["canary_key"])
        # review finding P1: a reference is keyed by the engine block (GPU product included), so a
        # job on another GPU product, version or mode is NOT compared with the existing ones
        revoked0 = registry_revoked(recs0)
        dec["references_of_other_engine_blocks"] = sorted(
            {str(r.get("engine_sha256")) for r in recs0
             if r.get("kind") == "reference" and r.get("canary_key") == dec["canary_key"]
             and r.get("engine_sha256") != dec["engine_sha256"] and r.get("rid") not in revoked0})
        if ref is None and dec["references_of_other_engine_blocks"]:
            log("canary: the registry holds %d reference(s) for this model under ANOTHER engine "
                "block (mode, versions or GPU product); this job is not compared with them"
                % len(dec["references_of_other_engine_blocks"]))
        if ref is not None:
            if against(ref):
                # normal mode: `against` only counts (record-only), so this says "compared"
                dec["reference"] = "matched" if mode == "bi" else "compared"
            else:
                ok, dec["reference"] = False, "mismatch"
                dec["reason"] = "a pre-canary disagrees with the registry reference of this model"
        else:
            firsts = [(p.get("gpu_uuids") or [None])[0] for p in pres]
            if len(pres) >= 2 and len({u for u in firsts if u}) >= 2:
                new = {"kind": "reference", "v": CANARY_VERSION, "mode": mode,
                       "engine_sha256": dec["engine_sha256"], "canary_key": dec["canary_key"],
                       "model_fingerprint": model_fp, "hash": pres[0]["hash"],
                       "tokens_file": pres[0]["tokens_file"],
                       "tokens_sha256": pres[0]["tokens_sha256"], "job": job_id,
                       "time": dec["time"], "epoch": dec["epoch"],
                       "established_by": [{"engine_id": p["engine_id"], "host": p.get("host"),
                                           "gpu_uuids": p.get("gpu_uuids"), "hash": p["hash"]}
                                          for p in pres]}
                registry_append(path, new)
                dec["reference"], dec["reference_rid"] = "established", new["rid"]
                # another job may have established one at the same moment: the first line of
                # the file is the reference, and this job must agree with it too
                first = registry_reference(registry_read(path), dec["engine_sha256"],
                                           dec["canary_key"])
                if first is not None and first.get("rid") != new["rid"]:
                    if against(first):
                        dec["reference"] = "matched" if mode == "bi" else "compared"
                    else:
                        ok, dec["reference"] = False, "mismatch"
                        dec["reason"] = "disagrees with a reference established concurrently"
    # bi: "pass" = exact identity held. normal: a decision that was not refused for another reason
    # (GPU identity, differing engine blocks) is "record_only": drawn, counted, nothing gated (D-P1)
    dec["result"] = ("pass" if mode == "bi" else "record_only") if ok else "fail"
    registry_append(path, dec)
    log("canary decision of job %s: %s (reference %s)%s"
        % (job_id, dec["result"], dec["reference"], (": " + dec["reason"]) if dec["reason"] else ""))
    return ok, dec


class CanaryPostMismatch(Exception):
    """A post-canary of an engine differs from its own pre-canary (exit code 43)."""

    def __init__(self, rec: dict):
        Exception.__init__(self, "post-canary differs from the pre-canary")
        self.rec = rec


def save_diag(out_root: str, job_id: str, worker: int, cache_dir: Optional[str],
              info: dict) -> Optional[str]:
    """Keep the node compile caches of an engine whose canary disagreed (finding BI-6): a
    tar.gz of the vllm / triton / inductor sub-directories under
    <out-root>/canary/diag/<job>/, written before the caches are deleted. Never raises."""
    try:
        import tarfile
        d = os.path.join(canary_dir(out_root), "diag", _safe_tag(job_id))
        os.makedirs(d, exist_ok=True)
        write_json_atomic(os.path.join(d, "w%d_info.json" % worker),
                          {k: v for k, v in info.items() if not k.startswith("_")})
        if not cache_dir or not os.path.isdir(cache_dir):
            return d
        t0 = time.time()
        dst = os.path.join(d, "w%d_caches.tar.gz" % worker)
        tmp = "%s.tmp.%d" % (dst, os.getpid())

        def keep(ti):
            return ti if (ti.isfile() or ti.isdir() or ti.issym()) else None
        with tarfile.open(tmp, "w:gz", compresslevel=3) as tf:
            for sub in ("vllm", "triton", "inductor"):
                p = os.path.join(cache_dir, sub)
                if os.path.isdir(p):
                    tf.add(p, arcname=sub, filter=keep)
        os.replace(tmp, dst)
        log("canary diagnostics kept: %s (%d bytes, %.1f s)" % (dst, os.path.getsize(dst),
                                                                time.time() - t0))
        return d
    except Exception as e:                   # noqa: BLE001  diagnostics must not mask exit 42
        log("canary diagnostics could not be kept: %r" % (e,))
        return None


# ----------------------------------------------------------------------------------------------
# Running shards
# ----------------------------------------------------------------------------------------------

def run_set(engine, ctx: Ctx, set_name: str, rows: Sequence[dict], ids: Sequence[Sequence[int]],
            out_root: str, job_id: str, model_fp: str, budget: int = DEFAULT_SHARD_TOKEN_BUDGET,
            worker: int = 0, skip_special_tokens: bool = True,
            extra_marker: Optional[dict] = None, max_shards: Optional[int] = None,
            assigned: Optional[Sequence[int]] = None, engine_info: Optional[dict] = None,
            allow_code_change: Sequence[str] = (), written: Optional[List[str]] = None,
            shard_check: Optional[Callable[[str, int], Optional[dict]]] = None) -> dict:
    """Sample the unfinished shards of one set (all of them, or the assigned ones). Returns
    counts. `engine_info`: the engine block of the protocol (required for a real engine; the
    fake engine defaults to the fake block of the registered mode). `written` collects the
    marker paths this call wrote (a failing post-canary renames them). `shard_check(set, k)` is
    called after the samples of a shard were drawn and BEFORE anything of it is written (the
    per-shard post-canary); it returns marker fields or raises, and then the shard is not
    written."""
    if engine_info is None:
        if not getattr(engine, "synthetic", False):
            raise ProtocolError("run_set: a real engine needs its engine block")
        engine_info = engine_block(REGISTERED_ENGINE_MODE, fake=True)
    plan = make_plan(set_name, [r["id"] for r in rows], [len(x) for x in ids],
                     ctx.n_samples(set_name), budget)
    protocol = protocol_record(ctx, plan, skip_special_tokens, engine_info)
    sdir = set_dir(out_root, ctx.key(), set_name)
    code = code_sha256()
    todo, n_done = todo_shards(sdir, plan, protocol, model_fp, code, allow_code_change)
    mine = list(todo) if assigned is None else [k for k in assigned if k in set(todo)]
    job_dir = os.path.join(sdir, job_id)
    stats = {"set": set_name, "plan_id": plan.plan_id, "shards": len(plan.shards),
             "done_before": n_done, "todo": len(todo), "mine": len(mine), "written": 0,
             "samples": 0, "new_tokens": 0, "seconds": 0.0}
    if not mine:
        return stats
    os.makedirs(job_dir, exist_ok=True)
    for k in (mine if max_shards is None else mine[:max_shards]):
        # No "marker exists in my own job directory -> skip" here (review finding C6): `todo`
        # already excludes every shard with a VALID marker, so a marker met at this point was
        # judged invalid by scan_done (data file missing or of another size, e.g. truncated
        # before a requeue with the same job id); the pair is overwritten atomically below.
        reqs = shard_requests(ctx, plan, k, rows, ids)
        if len({q.seed for q in reqs}) != len(reqs):
            raise ProtocolError("duplicate request seeds inside shard %d of %s" % (k, set_name))
        t0 = time.time()
        outs = engine.generate(reqs)
        dt = time.time() - t0
        recs = [make_record(q, o) for q, o in zip(reqs, outs)]
        n_tok = sum(len(r["token_ids"]) for r in recs)
        a, b = plan.shards[k]
        marker = {"plan_id": plan.plan_id, "protocol": protocol,
                  "protocol_sha256": sha256_json(protocol), "model_fingerprint": model_fp,
                  "unit_range": [a, b], "first_unit": rows[a]["id"], "last_unit": rows[b - 1]["id"],
                  "job_id": job_id, "worker": worker, "host": socket.gethostname(),
                  "seconds": round(dt, 2), "new_tokens": n_tok,
                  "node_clock_end": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                  "time_end": round(time.time(), 3),
                  "shard_token_budget": int(budget), "engine_mode": engine_info["engine_mode"],
                  "code_sha256": code,
                  "allow_code_change": sorted(a_ for a_ in allow_code_change if a_) or None,
                  "synthetic": bool(getattr(engine, "synthetic", False))}
        if ctx.mode == "eval":
            marker["shard_seed"] = str(eval_shard_seed(ctx.run, ctx.step,
                                                       EVAL_SHARD_BASE[set_name] + k))
        if extra_marker:
            marker.update(extra_marker)
        if shard_check is not None:
            upd = shard_check(set_name, k)   # raises CanaryPostMismatch: nothing is written
            if upd:
                marker.update(upd)
        done_path = write_shard(job_dir, k, recs, marker)
        if written is not None:
            written.append(done_path)
        stats["written"] += 1
        stats["samples"] += len(recs)
        stats["new_tokens"] += n_tok
        stats["seconds"] += dt
        log("%s %s shard %d/%d: %d samples, %d new tokens, %.1f s (%.0f tok/s)%s"
            % (ctx.key(), set_name, k + 1, len(plan.shards), len(recs), n_tok, dt,
               n_tok / max(dt, 1e-9), "  [over 20 min]" if dt > 1200 else ""))
    return stats


def check_seed_separation(ctx: Ctx, sets: Sequence[str], other_runs: Sequence[str] = ()) -> None:
    """week1_engineering.yaml 'seeds.properties': an evaluation's sampler seed differs from the
    base readout's sampler seeds of the same base and from every other run's step-0 seed."""
    if ctx.mode != "eval":
        return
    mine = eval_seed(ctx.run, ctx.step)
    base = parse_run(ctx.run)["base"]
    others = {readout_sampler_seed(base, s) for s in SETS}
    for r in other_runs:
        if r == ctx.run:
            continue
        others.add(eval_seed(r, 0))
    if ctx.step != 0:
        others.add(eval_seed(ctx.run, 0))
    if mine in others:
        raise ProtocolError("evaluation sampler seed collides with another stream")


def default_job_id() -> str:
    j = os.environ.get("SLURM_JOB_ID")
    if j:
        a = os.environ.get("SLURM_ARRAY_TASK_ID")
        return "job%s%s" % (j, ("_%s" % a) if a else "")
    return "local_%s_%d_%d" % (socket.gethostname().split(".")[0], os.getpid(), int(time.time()))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="RouteProgress reading sampler (vLLM offline)")
    ap.add_argument("--model", required=True, help="bf16 model directory")
    ap.add_argument("--prompts-dir", required=True, help="directory of s0/prompts/*.jsonl")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--mode", required=True, choices=["readout", "eval"])
    ap.add_argument("--base", default=None, help="readout: label of the base (checkpoint name)")
    ap.add_argument("--run", default=None, help="eval: rp.run = <base>__lr<tag>__s<rl_seed>")
    ap.add_argument("--step", type=int, default=None)
    ap.add_argument("--sets", required=True, help="comma-separated, sampled in this order")
    ap.add_argument("--other-runs", default="", help="eval: run names whose step-0 seeds must "
                    "differ from this evaluation's seed")
    ap.add_argument("--job-id", default=None)
    ap.add_argument("--gpus", default=None, help="comma-separated GPU ids (default: "
                    "CUDA_VISIBLE_DEVICES, else 0)")
    ap.add_argument("--tensor-parallel-size", type=int, default=1,
                    help="GPUs per engine (1 for <= 4.3B; larger models later)")
    ap.add_argument("--shard-token-budget", type=int, default=DEFAULT_SHARD_TOKEN_BUDGET)
    ap.add_argument("--engine-mode", default=REGISTERED_ENGINE_MODE, choices=list(ENGINE_MODES),
                    help="bi = batch-invariant engine with deterministic reductions (registered "
                    "mode, D-R1); normal = the pre-declared fallback (D-R5)")
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--no-skip-special-tokens", action="store_true",
                    help="keep special tokens in the text (default: skipped, as verl's reward text)")
    ap.add_argument("--canary-only", action="store_true",
                    help="start the engines, draw and compare the pre-canary, write no shard")
    ap.add_argument("--canary-min-identical", type=int, default=NORMAL_CANARY_MIN_IDENTICAL,
                    help="IGNORED since rp-readout-1.2 (D-P1): normal-mode canaries are record-only, "
                    "no identity count gates anything; the option is still parsed (another value "
                    "than the default: engineering only)")
    ap.add_argument("--canary-timeout", type=float, default=3600.0,
                    help="seconds the engines of a job wait for each other's pre-canary")
    ap.add_argument("--engineering", action="store_true",
                    help="smoke / timing output; --out-root must then contain /eng/")
    ap.add_argument("--limit-units", type=int, default=None, help="engineering only")
    ap.add_argument("--max-shards", type=int, default=None, help="engineering only")
    ap.add_argument("--no-canary", action="store_true", help="engineering only: no canary")
    ap.add_argument("--allow-code-change", action="append", default=[], metavar="SHA256",
                    help="engineering only: continue a stream whose markers carry this old code "
                    "sha256 (logged in the new markers)")
    ap.add_argument("--break-stale-lock", default=None, metavar="JOB_ID",
                    help="engineering only: take over a WRITER.lock of this job id whose job "
                    "cannot be checked with squeue ('unreadable': a lock that is not JSON)")
    ap.add_argument("--tokenizer", default=None, help="default: <model>/tokenizer.json")
    ap.add_argument("--plan-only", action="store_true", help="print the plans and exit")
    ap.add_argument("--fake-engine", action="store_true", help="dry run without vLLM "
                    "(engineering only; markers carry synthetic = true)")
    ap.add_argument("--no-verify", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--worker-index", type=int, default=None, help=argparse.SUPPRESS)
    return ap


def _gpu_groups(args) -> List[List[str]]:
    if args.gpus:
        g = [x for x in args.gpus.split(",") if x != ""]
    else:
        env = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        g = [x for x in env.split(",") if x != ""] or ["0"]
    if len(set(g)) != len(g):
        raise SystemExit("a GPU id is listed twice (%s): every engine needs its own GPU (two "
                         "engines on one card are not a paired canary, D-R2)" % ",".join(g))
    tp = args.tensor_parallel_size
    if tp < 1 or len(g) % tp:
        raise SystemExit("%d GPUs cannot be split into engines of %d" % (len(g), tp))
    return [g[i:i + tp] for i in range(0, len(g), tp)]


def validate_args(args) -> Tuple[Ctx, List[str]]:
    ctx = make_ctx(args.mode, args.base, args.run, args.step)
    sets = [s for s in args.sets.split(",") if s]
    if not sets or len(set(sets)) != len(sets) or any(s not in SETS for s in sets):
        raise SystemExit("--sets must be distinct names of %s" % sorted(SETS))
    for s in sets:
        ctx.n_samples(s)
    eng = "/eng/" in (os.path.abspath(args.out_root) + "/")
    if args.engineering != eng:
        raise SystemExit("engineering output goes under a path containing /eng/ and needs "
                         "--engineering; registered output must not contain /eng/")
    if (args.limit_units is not None or args.max_shards is not None or args.fake_engine
            or args.no_verify) and not args.engineering:
        raise SystemExit("--limit-units / --max-shards / --fake-engine / --no-verify need "
                         "--engineering")
    if (getattr(args, "no_canary", False) or getattr(args, "allow_code_change", None)
            or getattr(args, "break_stale_lock", None) is not None
            or getattr(args, "canary_min_identical", NORMAL_CANARY_MIN_IDENTICAL)
            != NORMAL_CANARY_MIN_IDENTICAL) and not args.engineering:
        raise SystemExit("--no-canary / --allow-code-change / --break-stale-lock / another "
                         "--canary-min-identical need --engineering (never used for registered "
                         "streams)")
    if getattr(args, "canary_only", False) and (args.plan_only or getattr(args, "no_canary", False)):
        raise SystemExit("--canary-only excludes --plan-only and --no-canary")
    n_can = CANARY_UNITS * CANARY_PER_UNIT
    if not 1 <= getattr(args, "canary_min_identical", NORMAL_CANARY_MIN_IDENTICAL) <= n_can:
        raise SystemExit("--canary-min-identical must lie in 1..%d" % n_can)
    if args.shard_token_budget <= 0:
        raise SystemExit("--shard-token-budget must be positive")
    return ctx, sets


def prepare(args, sets: List[str]):
    """Model fingerprint, tokenised units of every set."""
    verify = not args.no_verify
    model_fp, fp_info = model_fingerprint(args.model, require_bf16=verify)
    tok = None if args.fake_engine and args.no_verify else \
        load_tokenizer(args.tokenizer or args.model, verify_sha=verify)
    data = {}
    for s in sets:
        rows = load_units(s, args.prompts_dir, verify_sha=verify)
        if args.limit_units is not None:
            rows = rows[:args.limit_units]
        ids = tokenize_units(tok, s, rows) if tok is not None else \
            [[BOS_ID] + [1] * (len(r["prompt"]) // 4) for r in rows]
        data[s] = (rows, ids)
    return model_fp, fp_info, data


def resolve_engine_info(args, gpu_ids: Sequence[str]) -> Tuple[dict, Tuple[str, ...]]:
    """(engine block of the protocol, engine keys to ignore when comparing with markers). The
    GPU product is read with nvidia-smi; only --plan-only may go on without it (it then
    compares the markers without that one key and says so)."""
    mode = getattr(args, "engine_mode", REGISTERED_ENGINE_MODE)
    tp = args.tensor_parallel_size
    gmu = args.gpu_memory_utilization
    if args.fake_engine:
        return engine_block(mode, args.max_num_seqs, tp, fake=True,
                            gpu_memory_utilization=gmu), ()
    name, why = gpu_product(gpu_ids)
    if name is None:
        if not args.plan_only:
            raise ProtocolError("the GPU product name is part of the protocol and could not be "
                                "read: %s" % why)
        log("plan-only: GPU product unknown here (%s); markers are compared without it" % why)
        return engine_block(mode, args.max_num_seqs, tp, None,
                            gpu_memory_utilization=gmu), ("gpu_name",)
    return engine_block(mode, args.max_num_seqs, tp, name, gpu_memory_utilization=gmu), ()


def plan_todo(args, ctx: Ctx, sets: List[str], model_fp: str, data: dict,
              engine_info: Optional[dict] = None, ignore_engine_keys: Sequence[str] = ()
              ) -> Dict[str, dict]:
    skip_special = not args.no_skip_special_tokens
    if engine_info is None:
        engine_info, ignore_engine_keys = resolve_engine_info(args, _own_gpu_ids())
    code = code_sha256()
    out = {}
    for s in sets:
        rows, ids = data[s]
        plan = make_plan(s, [r["id"] for r in rows], [len(x) for x in ids], ctx.n_samples(s),
                         args.shard_token_budget)
        sdir = set_dir(args.out_root, ctx.key(), s)
        todo, n_done = todo_shards(sdir, plan,
                                   protocol_record(ctx, plan, skip_special, engine_info),
                                   model_fp, code, getattr(args, "allow_code_change", ()),
                                   ignore_engine_keys)
        out[s] = {"set": s, "units": len(rows), "n_samples": plan.n_samples,
                  "shards": len(plan.shards), "plan_id": plan.plan_id, "done": n_done,
                  "todo": todo, "dir": sdir}
    return out


def split_todo(todo: Dict[str, dict], sets: List[str], n_workers: int) -> List[Dict[str, List[int]]]:
    """Round-robin over the unfinished shards of all sets, in set order."""
    assign: List[Dict[str, List[int]]] = [{s: [] for s in sets} for _ in range(n_workers)]
    i = 0
    for s in sets:
        for k in todo[s]["todo"]:
            assign[i % n_workers][s].append(k)
            i += 1
    return assign


def _own_gpu_ids() -> List[str]:
    return [x for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x != ""] or ["0"]


def _fake_variant(worker: int, phase: str) -> int:
    """Test hook of the fake engine only: RP_FAKE_ENGINE_DEVIATE="w1:pre" makes worker 1 a
    deviating engine from its start, "w0:post" makes worker 0 deviate after it wrote its first
    shard, "w0:final" after its last shard (before the final post-canary); "w0:term" ends
    worker 0 as a SIGTERM would, after the samples of its second shard were drawn."""
    spec = os.environ.get("RP_FAKE_ENGINE_DEVIATE", "")
    return 1 if ("w%d:%s" % (worker, phase)) in [x for x in spec.split(",") if x] else 0


def _wait_decision(coord: str, ppid: int, timeout: float) -> dict:
    path = os.path.join(coord, "decision.json")
    t_end = time.time() + timeout
    while time.time() < t_end:
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        if os.getppid() != ppid:
            return {"go": False, "exit": 1, "reason": "the parent process is gone"}
        time.sleep(0.25)
    return {"go": False, "exit": 1, "reason": "no decision within %.0f s" % timeout}


def worker_main(args, ctx: Ctx, sets: List[str], worker: int, job_id: str,
                assign: Optional[Dict[str, List[int]]] = None, coord: Optional[str] = None,
                gpu_ids: Optional[Sequence[str]] = None, solo: bool = True) -> int:
    old_handler = signal.signal(signal.SIGTERM, _on_term)
    try:
        return _worker(args, ctx, sets, worker, job_id, assign, coord, gpu_ids, solo)
    finally:
        _cleanup()                           # ignores SIGTERM while it runs; releases the locks
        signal.signal(signal.SIGTERM, old_handler)   # never leak the raising handler to a caller


def _worker(args, ctx: Ctx, sets: List[str], worker: int, job_id: str,
            assign: Optional[Dict[str, List[int]]] = None, coord: Optional[str] = None,
            gpu_ids: Optional[Sequence[str]] = None, solo: bool = True) -> int:
    """One engine: [locks] -> weight check -> GPU identity -> engine -> pre-canary -> decision
    -> shards (each: samples, post-canary, then the files) -> final post-canary. `solo`: this process is the only engine of the job (it takes the
    writer locks and decides on its own canary); otherwise a parent holds the locks and, with
    `coord`, compares the pre-canaries of all engines."""
    cache = setup_node_cache("%s_w%d" % (job_id, worker))
    gpu_ids = list(gpu_ids) if gpu_ids else _own_gpu_ids()
    log("worker %d, node cache %s, CUDA_VISIBLE_DEVICES=%s"
        % (worker, cache, os.environ.get("CUDA_VISIBLE_DEVICES")))
    skip_special = not args.no_skip_special_tokens
    mode = args.engine_mode
    engine_info, ignore = resolve_engine_info(args, gpu_ids)
    model_fp, fp_info, data = prepare(args, sets)
    check_seed_separation(ctx, sets, [r for r in args.other_runs.split(",") if r])
    todo = plan_todo(args, ctx, sets, model_fp, data, engine_info, ignore)
    if args.plan_only:
        for s in sets:
            d = dict(todo[s])
            d["todo"] = len(d["todo"])
            print(json.dumps(d))
        return 0
    if assign is None:
        assign = {s: todo[s]["todo"] for s in sets}
    mine = {s: [k for k in assign.get(s, []) if k in set(todo[s]["todo"])] for s in sets}
    use_canary = not args.no_canary
    if solo and not args.canary_only and not any(mine.values()):
        log("%s: every shard of %s is finished, nothing to do" % (ctx.key(), ",".join(sets)))
        return 0
    if solo:
        locks = {}
        if not args.canary_only:
            for s in sets:
                if mine[s]:
                    locks[s] = acquire_writer_lock(todo[s]["dir"], job_id, args.engineering,
                                                   args.break_stale_lock)
    else:
        locks = json.loads(os.environ.get("RP_READOUT_LOCKS") or "{}")
    # ---- before the engine starts: the weights as read on this node, the GPU it will use
    wcheck = {"skipped": "--no-verify"} if args.no_verify else weight_check(args.model)
    gpu_pre = gpu_identity(gpu_ids, fake=args.fake_engine)
    log("weight check: %s" % json.dumps(wcheck, sort_keys=True))
    log("GPU identity (start): %s" % json.dumps(gpu_pre, sort_keys=True))
    engine_id = "%s/w%d/%s/%d/%d" % (job_id, worker, socket.gethostname().split(".")[0],
                                     os.getpid(), int(time.time()))
    engine = None
    try:
        if args.fake_engine:
            engine = FakeEngine(variant=_fake_variant(worker, "pre"))
            env_set = dict(ENGINE_ENV[mode])
        else:
            # nvidia-smi numbers GPUs by PCI bus; make CUDA number them the same way, so that the
            # identity block above describes the device this engine really uses
            os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            engine = VllmEngine(args.model, args.tensor_parallel_size, args.gpu_memory_utilization,
                                args.max_num_seqs, skip_special, mode=mode)
            env_set = dict(engine.env, CUDA_DEVICE_ORDER="PCI_BUS_ID",
                           CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES"))
        info = {"engine_id": engine_id, "job": job_id, "worker": worker,
                "host": socket.gethostname(), "pid": os.getpid(), "gpu": gpu_pre,
                "gpu_uuids": gpu_uuids(gpu_pre), "mode": mode,
                "engine_sha256": sha256_json(engine_info), "engine": engine_info,
                "model_fingerprint": model_fp, "model": os.path.abspath(args.model),
                "code_sha256": code_sha256(), "engineering": bool(args.engineering),
                "synthetic": bool(args.fake_engine), "stream": ctx.key()}
        pre = creqs = None
        canary_mark = {"used": False}
        if use_canary:
            rows0, ids0 = data[sets[0]]
            creqs = canary_requests(model_fp, rows0, ids0)
            info.update({"set": sets[0], "canary_key": canary_key(sets[0], creqs)})
            pre = canary_measure(engine, creqs, "pre", info, args.out_root)
            if coord is None:
                ok, dec = decide_pre(args.out_root, model_fp, mode, [pre],
                                     args.canary_min_identical, job_id, args.canary_only,
                                     require_distinct_gpus=not args.engineering)
                verdict = {"go": ok and not args.canary_only,
                           "exit": _decision_exit(ok, dec), "decision": dec}
            else:
                write_json_atomic(os.path.join(coord, "pre_w%d.json" % worker), pre)
                verdict = _wait_decision(coord, os.getppid(), args.canary_timeout)
            if not verdict.get("go"):
                code = int(verdict.get("exit", 1))
                if code == EXIT_CANARY_MISMATCH:
                    save_diag(args.out_root, job_id, worker, cache,
                              dict(pre, decision=verdict.get("decision"), engine_env=env_set))
                log("worker %d stops after the pre-canary (exit %d%s)"
                    % (worker, code, ", canary-only" if args.canary_only and code == 0 else
                       ": %s" % (verdict.get("reason")
                                 or (verdict.get("decision") or {}).get("reason", ""))))
                return code
            canary_mark = {"used": True, "engine_id": engine_id, "pre_hash": pre["hash"],
                           "canary_key": info["canary_key"], "gate": CANARY_GATE[mode],
                           "registry": os.path.relpath(registry_path(args.out_root, model_fp),
                                                       args.out_root),
                           "reference": (verdict.get("decision") or {}).get("reference")}
        elif args.canary_only:
            raise SystemExit("--canary-only excludes --no-canary")
        written: List[str] = []

        def shard_check(set_name: str, k: int) -> Optional[dict]:
            """The post-canary of one shard: drawn after the shard's samples, before its files
            are written (review finding C2). A job ended by SIGTERM thus leaves no marker whose
            samples were not followed by a passing canary of the same engine."""
            if args.fake_engine and _fake_variant(worker, "term") and written:
                raise SystemExit(143)         # test hook: SIGTERM after the samples of shard 2
            if not use_canary:
                return None
            if args.fake_engine and _fake_variant(worker, "post") and written:
                engine.variant = 1            # test hook: deviates after its first shard
            seq = len(written) + 1
            post = canary_measure(engine, creqs, "post", info, args.out_root, pre=pre,
                                  min_identical=args.canary_min_identical,
                                  extra={"seq": seq, "final": False,
                                         "after_shard": [set_name, int(k)],
                                         "shards_written": len(written)})
            if post["status"] == "fail":      # bi only; a normal-mode post-canary is "record_only"
                raise CanaryPostMismatch(post)
            return {"canary": dict(canary_mark, post_seq=seq, post_hash=post["hash"],
                                   post_rid=post["rid"], post_epoch=post["epoch"])}
        extra = {"model": os.path.abspath(args.model), "model_info": fp_info,
                 "engineering": bool(args.engineering), "engine_env": env_set,
                 "engine_args": {"gpu_memory_utilization": args.gpu_memory_utilization,
                                 "tensor_parallel_size": args.tensor_parallel_size,
                                 "max_num_seqs": args.max_num_seqs},
                 "gpu": gpu_pre, "weight_check": wcheck, "canary": canary_mark}
        try:
            for s in sets:
                if not mine[s]:
                    log("%s %s: nothing to do for worker %d" % (ctx.key(), s, worker))
                    continue
                rows, ids = data[s]
                st = run_set(engine, ctx, s, rows, ids, args.out_root, job_id, model_fp,
                             args.shard_token_budget, worker, skip_special_tokens=skip_special,
                             extra_marker=dict(extra, writer_lock=locks.get(s)),
                             max_shards=args.max_shards, assigned=mine[s],
                             engine_info=engine_info, allow_code_change=args.allow_code_change,
                             written=written, shard_check=shard_check)
                log("%s" % json.dumps(st))
            if use_canary and written:
                if args.fake_engine and _fake_variant(worker, "final"):
                    engine.variant = 1        # test hook: deviates after its last shard
                gpu_end = gpu_identity(gpu_ids, fake=args.fake_engine)
                post = canary_measure(engine, creqs, "post", info, args.out_root, pre=pre,
                                      min_identical=args.canary_min_identical,
                                      extra={"gpu_end": gpu_end, "seq": len(written),
                                             "final": True, "shards_written": len(written)})
                if post["status"] == "fail":  # bi only
                    raise CanaryPostMismatch(post)
        except CanaryPostMismatch as e:
            for p in written:
                try:
                    os.replace(p, p + ".suspect")
                except OSError as e2:
                    log("could not rename %s: %r" % (p, e2))
            log("POST-CANARY DIFFERS from the pre-canary of %s (seq %s%s): the shard just drawn "
                "is not written, %d markers of this engine renamed to .suspect (not counted)"
                % (engine_id, e.rec.get("seq"), ", final" if e.rec.get("final") else "",
                   len(written)))
            return EXIT_CANARY_POST
    finally:
        engine = None
        _cleanup()
    return 0


def _decision_exit(ok: bool, dec: dict) -> int:
    """0; 42 for a canary disagreement; 1 for a refusal that is no canary result (GPU identity),
    so that it is not counted as a failed attempt of D-R5."""
    if ok:
        return 0
    return 1 if dec.get("refusal") else EXIT_CANARY_MISMATCH


def _issue_worker_token(coord: str, worker: int) -> str:
    tok = os.urandom(16).hex()
    write_bytes_atomic(os.path.join(coord, "token_w%d" % worker), tok.encode("ascii"))
    return tok


def _claim_worker_token(coord: Optional[str], worker: int) -> bool:
    """True when this process is the engine `worker` that parent_main started: the parent wrote
    a one-time token into the job's coordination directory and passed it in the environment
    (review finding C4: --worker-index given by hand skipped the two-engine rule and the lock)."""
    tok = os.environ.get("RP_READOUT_TOKEN")
    if not coord or not tok:
        return False
    p = os.path.join(coord, "token_w%d" % worker)
    try:
        with open(p, encoding="ascii") as f:
            ok = f.read().strip() == tok
        os.remove(p)                         # one use
    except (OSError, ValueError):
        return False
    return ok


def _reap(procs: Sequence, grace: float = 5.0, term_wait: float = 20.0) -> None:
    """Children still alive when the parent leaves (SIGTERM, error): wait a few seconds -- the
    signal that reached the parent may have reached them too, and a second SIGTERM would only
    interrupt their cleanup --, then terminate the survivors, then kill what is left."""
    alive = [p for p in procs if p.poll() is None]
    if not alive:
        return
    t_end = time.time() + grace
    while time.time() < t_end and any(p.poll() is None for p in alive):
        time.sleep(0.2)
    for p in alive:
        if p.poll() is None:
            p.terminate()
    t_end = time.time() + term_wait
    while time.time() < t_end and any(p.poll() is None for p in alive):
        time.sleep(0.2)
    for p in alive:
        if p.poll() is None:
            p.kill()
    for p in alive:
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass


def _parent_canary(args, procs: Sequence, coord: str, model_fp: str, job_id: str) -> int:
    """Collect the pre-canary of every engine, decide, publish the decision. Returns 0 (go, or
    canary-only pass), EXIT_CANARY_MISMATCH, or 1 (an engine died or timed out)."""
    n = len(procs)
    pres: Dict[int, dict] = {}
    t_end = time.time() + args.canary_timeout
    fail = None
    while len(pres) < n and fail is None:
        dead = [w for w, p in enumerate(procs) if w not in pres and p.poll() is not None]
        for w in range(n):
            p = os.path.join(coord, "pre_w%d.json" % w)
            if w not in pres and os.path.exists(p):
                with open(p, encoding="utf-8") as f:
                    pres[w] = json.load(f)
        dead = [w for w in dead if w not in pres]
        if dead:
            fail = "worker %d left (rc %s) before its pre-canary" % (dead[0],
                                                                     procs[dead[0]].returncode)
        elif time.time() > t_end:
            fail = "no pre-canary from every engine within %.0f s" % args.canary_timeout
        elif len(pres) < n:
            time.sleep(0.25)
    if fail is not None:
        log("canary: %s; no shard is written" % fail)
        write_json_atomic(os.path.join(coord, "decision.json"),
                          {"go": False, "exit": 1, "reason": fail})
        return 1
    ok, dec = decide_pre(args.out_root, model_fp, args.engine_mode, [pres[w] for w in range(n)],
                         args.canary_min_identical, job_id, args.canary_only,
                         require_distinct_gpus=not args.engineering)
    code = _decision_exit(ok, dec)
    write_json_atomic(os.path.join(coord, "decision.json"),
                      {"go": bool(ok and not args.canary_only), "exit": code, "decision": dec})
    return code


def parent_main(args, ctx: Ctx, sets: List[str], job_id: str, groups: List[List[str]],
                argv: Optional[Sequence[str]]) -> int:
    """One engine per GPU group, data-parallel over shards. The parent fixes the assignment,
    holds the writer locks and compares the engines' pre-canaries; every engine starts (also
    one without a shard: the canary needs its partner)."""
    old_handler = signal.signal(signal.SIGTERM, _on_term)
    procs: List = []
    try:
        all_gpus = [g for grp in groups for g in grp]
        engine_info, ignore = resolve_engine_info(args, all_gpus)
        model_fp, _info, data = prepare(args, sets)
        check_seed_separation(ctx, sets, [r for r in args.other_runs.split(",") if r])
        todo = plan_todo(args, ctx, sets, model_fp, data, engine_info, ignore)
        del data
        if not args.canary_only and not any(todo[s]["todo"] for s in sets):
            log("%s: every shard of %s is finished, nothing to do" % (ctx.key(), ",".join(sets)))
            return 0
        locks = {}
        if not args.canary_only:
            for s in sets:
                if todo[s]["todo"]:
                    locks[s] = acquire_writer_lock(todo[s]["dir"], job_id, args.engineering,
                                                   args.break_stale_lock)
        assign = split_todo(todo, sets, len(groups))
        coord = None if args.no_canary else setup_coord_dir(job_id)
        base_cmd = [sys.executable, "-I", os.path.abspath(__file__)] + list(
            sys.argv[1:] if argv is None else argv)
        if not args.job_id:
            base_cmd += ["--job-id", job_id]
        for w, g in enumerate(groups):
            if coord is None and not any(assign[w].values()):
                continue
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ",".join(g)
            env["RP_READOUT_ASSIGN"] = json.dumps(assign[w])
            env["RP_READOUT_LOCKS"] = json.dumps(locks)
            env.pop("RP_READOUT_TOKEN", None)
            if coord is not None:
                env["RP_READOUT_COORD"] = coord
                env["RP_READOUT_TOKEN"] = _issue_worker_token(coord, w)
            else:
                env.pop("RP_READOUT_COORD", None)
            procs.append(subprocess.Popen(base_cmd + ["--worker-index", str(w)], env=env))
        code = _parent_canary(args, procs, coord, model_fp, job_id) if coord is not None else 0
        rcs = [p.wait() for p in procs]
        log("%d workers finished with return codes %s (canary step: %d)" % (len(procs), rcs, code))
        if code != 0:
            return code
        if all(rc == 0 for rc in rcs):
            return 0
        for special in (EXIT_CANARY_MISMATCH, EXIT_CANARY_POST):
            if special in rcs:
                return special
        return 1
    finally:
        _reap(procs)
        _cleanup()
        signal.signal(signal.SIGTERM, old_handler)


def revoke_main(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(prog="rp_readout.py revoke-reference",
                                 description="append a revoke record for one canary reference")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--model-fingerprint", required=True)
    ap.add_argument("--reference-rid", required=True)
    ap.add_argument("--reason", required=True)
    a = ap.parse_args(argv)
    print(json.dumps(registry_revoke(a.out_root, a.model_fingerprint, a.reference_rid, a.reason),
                     sort_keys=True))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] == "revoke-reference":
        return revoke_main(raw[1:])
    args = build_parser().parse_args(argv)
    ctx, sets = validate_args(args)
    job_id = args.job_id or default_job_id()
    check_label(job_id, "job id")
    if args.worker_index is not None:        # internal: one engine of a multi-engine job
        coord = os.environ.get("RP_READOUT_COORD")
        claimed = _claim_worker_token(coord, args.worker_index)
        if not claimed and (coord is not None or not args.engineering):
            raise SystemExit("--worker-index is internal to a multi-engine job: this process was "
                             "not started by the job's parent (no valid one-time token)")
        assign = json.loads(os.environ["RP_READOUT_ASSIGN"])
        return worker_main(args, ctx, sets, args.worker_index, job_id, assign,
                           coord=coord, solo=False)
    groups = _gpu_groups(args)
    if args.plan_only:
        return worker_main(args, ctx, sets, 0, job_id, gpu_ids=[g for grp in groups for g in grp])
    if not args.engineering and len(groups) < 2:
        raise SystemExit("a registered readout or evaluation job needs >= 2 engines, so that "
                         "every engine's canary is checked against another engine (D-R2); this "
                         "job has %d GPU group(s)" % len(groups))
    if len(groups) == 1:
        if not args.fake_engine:
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(groups[0])
        return worker_main(args, ctx, sets, 0, job_id, gpu_ids=groups[0])
    return parent_main(args, ctx, sets, job_id, groups, argv)


if __name__ == "__main__":
    sys.exit(main())
