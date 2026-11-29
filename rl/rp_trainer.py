#!/usr/bin/env python3
"""RouteProgress: entry point of the fixed GRPO recipe on verl 0.9.1 (v1 trainer, sync mode).

    PYTHONPATH=$RP/rl:$RP/src PYTHONSAFEPATH=1 $RP/.venv/bin/python $RP/rl/rp_trainer.py \
        --config-path $RP/rl/config --config-name rp_grpo_gsm8k  rp.base=... rp.lr=... rp.gpus=... \
        rp.micro_bsz=...  +rp_rt.job_id=...  (the full command is built by rp_runlib.plan_launch)

The frozen recipe files (rp_grpo_gsm8k.yaml, rp_agent_loop.py, rp_ckpt.py, rp_seed.py, ...) are used
unchanged. This file adds, by subclassing verl's PPOTrainerSync and ActorRolloutRefWorker:

  * the continuity record of every step (rp_runlib.step_record): step, the 64 prompt indices, the lr
    of the update (read from the optimizer before the update), the lr verl logs, mean reward, step
    seed; written before the step's save, so a save never exists without its step record;
  * the light rolling checkpoint: at a step boundary >= rp_rt.light_interval_s (900 s) after the last
    save, the normal save path runs with save_contents [model, optimizer, extra] (no HF export); the
    frozen callback rp_ckpt keeps one light directory;
  * full saves at 20/40/60/80/100 through verl's own save_freq, plus a READY marker for the
    evaluation hook; PINNED markers are repaired before every light save (see rp_runlib.pin_full_saves);
  * the step-0 export (E9): on a fresh start the save path runs once at global step 0, before the
    first rollout; its tensors are compared with the base weights and the result is recorded;
  * the reference check (E7): at every job start the frozen KL reference's tensors are compared with
    the bf16 conversion of the base in models_bf16/<base>; a difference stops the job;
  * exact resume: verl restores model, optimizer, scheduler, RNG and the dataloader cursor from the
    newest save; this file refuses to start when rp_runlib.decide_start / verify_continuity object,
    and records job_start / job_end; every record carries the restart count of its incarnation (a job the
    scheduler restarts under its own id resumes from the last save: ops/v11/Q_TODO.md item 7);
  * rp_rt.stop_after_step (G0: stop after the full save of step 60; the run continues later from
    that save), and rp_rt.die_at_step (engineering runs only: hard kill for the resume test);
  * a stop request: the file <run dir>/STOP_AFTER_NEXT_SAVE (written by hand) ends the job cleanly at the first
    step boundary after a save of this job (job_end reason "stop_request"); nothing is deleted;
  * dynamic micro-batching (rp_rt.dynamic_bsz, rp_rt.token_cap) is checked as ONE switch with ONE cap; a
    registered run takes rp_runlib.DYNAMIC_BSZ_ADOPTED only;
  * per step a `timing` record (verl's per-phase seconds, whitelist rp_runlib.TIMING_KEYS) and, after the
    tenth step of a job, <job dir>/g0_projection.json (E12: timing and memory only; PREREG section 6);
  * in every worker process: the sha256 of the rp_runlib.py / rp_trainer.py it imported (compared with what
    the launcher verified, recorded in job_start), the D11 HIP_VISIBLE_DEVICES wrapper, and `device_id` for
    torch.distributed.init_process_group (verl 0.9.1 passes none).

Runtime knobs live in the extra top-level node `rp_rt` (added with +rp_rt.key=value by the
launcher); none of them changes the recipe. `rp_rt.compose_only=true` composes, validates and dumps
the configuration and exits before Ray and before any GPU use.
"""
import json
import os
import sys
import time

import hydra
import ray
from omegaconf import OmegaConf, open_dict

import rp_runlib as L
from verl.single_controller.base.decorator import Dispatch, register
from verl.trainer.main_ppo import run_ppo
from verl.trainer.ppo.utils import need_critic, need_reference_policy
from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync
from verl.utils.config import validate_config
from verl.utils.device import auto_set_device
from verl.workers.engine_workers import ActorRolloutRefWorker

LIGHT_CONTENTS = ["model", "optimizer", "extra"]
RT_DEFAULTS = {"job_id": None, "job_dir": None, "registered": True, "light_interval_s": L.LIGHT_INTERVAL_S,
               "step0_export": True, "retry": 0, "root_cause": "", "stop_after_step": None, "die_at_step": None,
               "resume_step": None, "compose_only": False, "compose_out": None, "ref_check": True,
               "dynamic_bsz": False, "token_cap": None, "restart_count": None}


def _num(x):
    return None if x is None else float(x)


def _is_cuda_build():
    import torch
    return getattr(torch.version, "hip", None) is None


def _patch_worker_visible_devices():
    """vLLM 0.24 (vllm.platforms.rocm, imported together with verl) copies CUDA_VISIBLE_DEVICES into
    HIP_VISIBLE_DEVICES at import time. A Ray worker process imports it while it still carries the job-wide list
    ("0,1"); Ray then gives the actor its own CUDA_VISIBLE_DEVICES ("0" / "1") and verl 0.9.1's
    Worker._setup_env_cuda_visible_devices asserts that the two agree (2-GPU smoke job 600063: "inconsistant
    values found: 0,1 and 1"). With one GPU both are "0", so only rp.gpus > 1 fails. On a CUDA build of torch
    (torch.version.hip is None) HIP_VISIBLE_DEVICES selects nothing: it is dropped right before verl's check.
    This module is imported in every worker process (the worker class is pickled by reference), so the wrapper
    is in place before any Worker.__init__ runs."""
    from verl.single_controller.base.worker import Worker
    orig = Worker._setup_env_cuda_visible_devices
    if getattr(orig, "_rp_wrapped", False):
        return
    Worker._setup_env_cuda_visible_devices = L.hip_dropping_setup(orig, _is_cuda_build)


def _current_cuda_device():
    import torch
    if not torch.cuda.is_available():
        return None
    return torch.device("cuda", torch.cuda.current_device())


def _patch_init_process_group():
    """verl 0.9.1 (utils/distributed.py, initialize_global_process_group_ray) calls
    torch.distributed.init_process_group(backend="cpu:gloo,cuda:nccl", rank, world_size, timeout, init_method)
    without device_id. The wrapper adds the actor's own device (each Ray actor sees exactly one GPU, cuda:0)
    for NCCL groups only; see rp_runlib.device_id_init_process_group. verl looks the function up on the
    module at call time, and this module is imported in every worker process before a Worker is built."""
    import torch.distributed as dist
    if getattr(dist.init_process_group, "_rp_wrapped", False):
        return
    dist.init_process_group = L.device_id_init_process_group(dist.init_process_group, _current_cuda_device)


_patch_worker_visible_devices()
_patch_init_process_group()
# what THIS process imported (review finding INT-V1): hashed at import time, compared with RP_CODE_SHA256
RP_IMPORTED_CODE = L.imported_code_sha256([L, sys.modules[__name__]])


class RPCleanStop(Exception):
    """Raised at the step boundary after rp_rt.stop_after_step: a planned, clean end of the job."""


def rt_knobs(config):
    """rp_rt node merged over the defaults; unknown keys are an error."""
    node = OmegaConf.select(config, "rp_rt", default=None)
    given = {} if node is None else OmegaConf.to_container(node, resolve=True)
    unknown = sorted(set(given) - set(RT_DEFAULTS))
    if unknown:
        raise ValueError(f"unknown rp_rt keys {unknown}")
    rt = dict(RT_DEFAULTS)
    rt.update(given)
    if rt["job_id"] is None:
        rt["job_id"] = os.environ.get("SLURM_JOB_ID")
    # Q item 7: the restart count of this incarnation (the launcher's plan gives it; else SLURM_RESTART_COUNT)
    rt["restart_count"] = L.restart_count_of(None if rt["restart_count"] is None else str(rt["restart_count"]))
    if not rt["root_cause"]:                       # free text: passed through the environment by the launcher
        rt["root_cause"] = os.environ.get("RP_ROOT_CAUSE", "")
    return rt


def check_recipe_invariants(config, rt):
    """The properties the continuity record and the save logic rely on. Raises on a violation."""
    c = config
    tr, ar, rp = c.trainer, c.actor_rollout_ref, c.rp
    problems = []
    if not tr.use_v1 or tr.v1.trainer_mode != "sync":
        problems.append("trainer.use_v1 must be true and trainer.v1.trainer_mode sync")
    if c.data.train_batch_size != L.PROMPTS_PER_STEP or ar.rollout.n != L.GROUP_SIZE:
        problems.append("64 prompts x 16 samples per step expected")
    per_rank, rem = divmod(L.PROMPTS_PER_STEP * L.GROUP_SIZE, int(rp.gpus))
    for name, mb in (("actor.ppo_micro_batch_size_per_gpu", ar.actor.ppo_micro_batch_size_per_gpu),
                     ("ref.log_prob_micro_batch_size_per_gpu", ar.ref.log_prob_micro_batch_size_per_gpu),
                     ("rollout.log_prob_micro_batch_size_per_gpu", ar.rollout.log_prob_micro_batch_size_per_gpu)):
        if rem or mb is None or per_rank % int(mb) != 0:
            problems.append(f"{name}={mb} does not divide the {per_rank} trajectories of one rank (verl asserts this)")
    # ops/v11/P_SPEC.md D-P3 / item 5 a: dynamic micro-batching is one switch for the update and the two
    # forward-only passes, with ONE token cap; the launcher states both in rp_rt. Off: every flag false (the
    # frozen yaml's value). On: every flag true and every cap equal to rp_rt.token_cap, which must hold at least
    # one full-length sequence. A registered run takes the adopted state only (rp_runlib.DYNAMIC_BSZ_ADOPTED).
    dyn = bool(rt["dynamic_bsz"])
    flags = {"actor.use_dynamic_bsz": OmegaConf.select(ar, "actor.use_dynamic_bsz", default=None),
             "rollout.log_prob_use_dynamic_bsz": OmegaConf.select(ar, "rollout.log_prob_use_dynamic_bsz", default=None),
             "ref.log_prob_use_dynamic_bsz": OmegaConf.select(ar, "ref.log_prob_use_dynamic_bsz", default=None)}
    wrong = sorted(k for k, v in flags.items() if v is not dyn)
    if wrong:
        problems.append(f"dynamic micro-batching is {'on' if dyn else 'off'} (rp_rt.dynamic_bsz) but {wrong} say otherwise: {flags}")
    if dyn:
        cap = rt["token_cap"]
        caps = {"actor.ppo_max_token_len_per_gpu": OmegaConf.select(ar, "actor.ppo_max_token_len_per_gpu", default=None),
                "rollout.log_prob_max_token_len_per_gpu": OmegaConf.select(ar, "rollout.log_prob_max_token_len_per_gpu", default=None),
                "ref.log_prob_max_token_len_per_gpu": OmegaConf.select(ar, "ref.log_prob_max_token_len_per_gpu", default=None)}
        longest = int(c.data.max_prompt_length) + int(c.data.max_response_length)
        if cap is None or any(v is None or int(v) != int(cap) for v in caps.values()):
            problems.append(f"dynamic micro-batching needs one token cap rp_rt.token_cap in all three keys, got {cap!r} and {caps}")
        elif int(cap) < longest:
            problems.append(f"token cap {cap} is below one full-length sequence ({longest} tokens)")
    elif rt["token_cap"] is not None:
        problems.append("rp_rt.token_cap is set while dynamic micro-batching is off")
    if ar.actor.ppo_mini_batch_size != c.data.train_batch_size or ar.actor.ppo_epochs != 1:
        problems.append("one update per rollout step needs ppo_mini_batch_size == train_batch_size and ppo_epochs 1")
    if tr.save_freq != L.FULL_EVERY or tr.total_training_steps != L.TOTAL_STEPS:
        problems.append("save_freq 20 and total_training_steps 100 expected")
    if tr.resume_mode != "auto":
        problems.append("trainer.resume_mode must be auto")
    if tr.get("max_actor_ckpt_to_keep", None) is not None:
        problems.append("max_actor_ckpt_to_keep must be null (pruning is done by rp_ckpt)")
    if tr.checkpoint_callback_class != "rp_ckpt.RPCheckpointCallback":
        problems.append("trainer.checkpoint_callback_class must be rp_ckpt.RPCheckpointCallback")
    if int(ar.rollout.seed) != int(rp.rl_seed) or int(c.data.seed) != int(rp.rl_seed):
        problems.append("rollout.seed and data.seed must equal rp.rl_seed")
    if rp.seed_rule != L.rp_seed.RULE_VERSION:
        problems.append(f"rp.seed_rule {rp.seed_rule} != {L.rp_seed.RULE_VERSION}")
    if ar.actor.optim.lr_warmup_steps != L.WARMUP_UPDATES or ar.actor.optim.lr_scheduler_type != "constant":
        problems.append("10 warm-up updates then constant expected")
    if "hf_model" not in list(ar.actor.checkpoint.save_contents):
        problems.append("actor.checkpoint.save_contents must contain hf_model (full saves carry the export)")
    # D-O2 / review finding F4: the micro-batch rule (largest divisor of 1024/gpus <= the plan value) leaves the
    # update unchanged only while every micro-batch's gradient is synchronised and reduced in f32. With
    # FSDP1 no_sync() the non-final micro-batches would accumulate unsharded gradients in the parameter
    # dtype (bf16). verl's engine defaults a MISSING key to true, so the key must be present and false.
    no_sync = OmegaConf.select(ar, "actor.fsdp_config.use_no_sync_for_gradient_accumulation", default=None)
    if no_sync is not False:
        problems.append(f"actor.fsdp_config.use_no_sync_for_gradient_accumulation must be false, got {no_sync!r}")
    out = os.path.normpath(str(rp.out))
    ckpt = os.path.normpath(str(tr.default_local_dir))
    if ckpt != os.path.join(out, "checkpoints"):
        problems.append("trainer.default_local_dir must be ${rp.out}/checkpoints")
    eng = L.is_eng_run(str(rp.run))
    want_parent = os.path.join(os.path.normpath(str(rp.root)), "runs", "eng" if eng else "rl")
    if os.path.dirname(out) != want_parent or os.path.basename(out) != str(rp.run):
        problems.append(f"rp.out must be {want_parent}/{rp.run}")
    if bool(rt["registered"]) == eng:
        problems.append("rp_rt.registered contradicts the run name (eng_ prefix = engineering only)")
    if not eng:
        if not rt["ref_check"] or not rt["step0_export"]:
            problems.append("ref_check and step0_export cannot be switched off for a registered run")
        if str(rp.run) != L.run_name(str(rp.base), str(rp.lr_tag), int(rp.rl_seed)):
            problems.append("rp.run of a registered run must be {base}__lr{lr_tag}__s{rl_seed}")
        if rt["die_at_step"] is not None or float(rt["light_interval_s"]) != L.LIGHT_INTERVAL_S:
            problems.append("die_at_step and a non-default light interval are engineering-only")
        if dyn != L.DYNAMIC_BSZ_ADOPTED:
            problems.append(f"a registered run takes dynamic micro-batching {'on' if L.DYNAMIC_BSZ_ADOPTED else 'off'} "
                            "(rp_runlib.DYNAMIC_BSZ_ADOPTED)")
    elif str(rp.base) != L.SMOKE_CHECKPOINT:
        problems.append(f"engineering runs use only {L.SMOKE_CHECKPOINT}")
    sa = rt["stop_after_step"]
    if sa is not None and (int(sa) % L.FULL_EVERY != 0 or not 0 < int(sa) <= L.TOTAL_STEPS):
        problems.append("rp_rt.stop_after_step must be a full-save step")
    if problems:
        raise ValueError("recipe invariants violated: " + "; ".join(problems))


# ------------------------------------------------------------------------------------------------
# worker: two extra RPCs on verl's hybrid worker
# ------------------------------------------------------------------------------------------------
class RPActorRolloutRefWorker(ActorRolloutRefWorker):
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def rp_set_save_contents(self, contents):
        """Swap the save contents of the actor's checkpoint manager; returns the previous list."""
        mgr = self.actor.engine.checkpoint_manager
        prev = list(mgr.checkpoint_save_contents)
        if "model" not in contents:
            raise ValueError("save contents must contain 'model'")
        mgr.checkpoint_save_contents = list(contents)
        return prev

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def rp_state_probe(self):
        """Optimizer / scheduler / precision state of this rank (cheap; no tensor leaves the worker)."""
        eng = self.actor.engine
        opt, sched = eng.optimizer, eng.lr_scheduler
        g = opt.param_groups[0]
        p = next(eng.module.parameters())
        out = {"rank": int(getattr(self, "rank", -1)), "lr": float(g["lr"]),
               "betas": [float(b) for b in g.get("betas", ())], "eps": g.get("eps"), "weight_decay": g.get("weight_decay"),
               "optimizer": type(opt).__name__, "sched_updates": int(sched.last_epoch),
               "master_dtype": str(p.dtype), "autocast_dtype": str(getattr(eng, "_autocast_dtype", None)),
               "save_contents": list(eng.checkpoint_manager.checkpoint_save_contents),
               "code_sha256": dict(RP_IMPORTED_CODE), "pg": dict(L.PG_STATE), "pid": os.getpid(),
               "host": os.uname().nodename}
        if self.ref is not None:
            out["ref_dtype"] = str(next(self.ref.engine.module.parameters()).dtype)
        return out


    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def rp_ref_compare(self, bf16_dir):
        """E7: the frozen reference's tensors against the bf16 conversion of the base (rank 0 reports).
        The gather is collective, so every rank runs it."""
        from verl.utils.fsdp_utils import get_fsdp_full_state_dict
        sd = get_fsdp_full_state_dict(self.ref.engine.module, offload_to_cpu=True, rank0_only=True)
        if int(getattr(self, "rank", 0)) != 0:
            return None
        from rp_eval_hook import compare_state_dict_with_dir
        return compare_state_dict_with_dir(sd, bf16_dir)


# ------------------------------------------------------------------------------------------------
# trainer
# ------------------------------------------------------------------------------------------------
class RPTrainerSync(PPOTrainerSync):
    def __init__(self, config):
        super().__init__(config)
        self.rp_rt = rt_knobs(config)
        check_recipe_invariants(config, self.rp_rt)
        rp = config.rp
        self.rp_run, self.rp_rl_seed, self.rp_lr = str(rp.run), int(rp.rl_seed), float(rp.lr)
        self.rp_ckpt_dir = str(config.trainer.default_local_dir)
        self.rp_continuity = os.path.join(str(rp.out), "continuity.jsonl")
        self.rp_policy = L.LightSavePolicy(float(self.rp_rt["light_interval_s"]))
        self._rp_fetches, self._rp_probe, self._rp_light_now = [], None, False
        self._rp_probes_all, self._rp_steps_done, self._rp_step_t0, self._rp_light_s = [], 0, None, None
        self._rp_t0 = time.time()

    # -- records ---------------------------------------------------------------------------------
    def _rp_append(self, rec):
        rec.setdefault("run", self.rp_run)
        rec.setdefault("slurm_job", self.rp_rt["job_id"])
        rec.setdefault("restart_count", int(self.rp_rt["restart_count"]))
        rec.setdefault("time", L.now_iso())
        rec.setdefault("t_unix", time.time())
        return L.append_record(self.rp_continuity, rec)

    # -- worker class ----------------------------------------------------------------------------
    def _init_resource_pool_mgr(self):
        super()._init_resource_pool_mgr()
        for role, cls in list(self.role_worker_mapping.items()):
            if getattr(cls, "__ray_actor_class__", None) is ActorRolloutRefWorker:
                self.role_worker_mapping[role] = ray.remote(RPActorRolloutRefWorker)

    def _rp_probe_workers(self):
        probes = self.actor_rollout_wg.rp_state_probe()
        self._rp_probes_all = probes
        p0 = probes[0]
        for p in probes[1:]:
            if (p["lr"], p["sched_updates"]) != (p0["lr"], p0["sched_updates"]):
                raise RuntimeError(f"ranks disagree on optimizer state: {probes}")
        return p0

    # -- start: refuse, resume or fresh; step-0 export ---------------------------------------------
    def _load_checkpoint(self):
        pinned = L.pin_full_saves(self.rp_ckpt_dir)
        decision = L.decide_start(self.rp_ckpt_dir, self.rp_continuity)
        if decision["action"] == "refuse":
            raise RuntimeError(f"start refused: {decision['reason']}")
        recs, torn = L.read_records(self.rp_continuity)
        if recs:
            v = L.verify_continuity(recs, lr=self.rp_lr, rl_seed=self.rp_rl_seed, run=self.rp_run)
            if not v["ok"]:
                raise RuntimeError("continuity record fails verification, the run is void: " + "; ".join(v["errors"][:8]))
        super()._load_checkpoint()                       # sets self.global_steps (0 on a fresh start)
        if int(self.global_steps) != int(decision["resume_step"] or 0):
            raise RuntimeError(f"verl resumed from step {self.global_steps}, decide_start said {decision}")
        planned = self.rp_rt["resume_step"]
        if planned is not None and int(planned) != int(self.global_steps):
            raise RuntimeError(f"launcher planned a resume from {planned}, verl loaded {self.global_steps}")
        probe = self._rp_probe_workers()
        if probe["sched_updates"] != int(self.global_steps):
            raise RuntimeError(f"{probe['sched_updates']} optimizer updates in the loaded state, step {self.global_steps}")
        if "float32" not in probe["master_dtype"] or probe["optimizer"] != "AdamW":
            raise RuntimeError(f"actor master weights / optimizer are not f32 AdamW: {probe}")
        # every process must run the files the launcher verified against the listing (INT-V1)
        code = {"task_runner": dict(RP_IMPORTED_CODE), "expected": os.environ.get(L.CODE_SHA_ENV, ""),
                "workers": [p.get("code_sha256") for p in self._rp_probes_all]}
        bad = L.code_sha_problems(RP_IMPORTED_CODE)
        for i, p in enumerate(self._rp_probes_all):
            bad += [f"worker {i}: {x}" for x in L.code_sha_problems(p.get("code_sha256") or {})]
        if bad:
            raise RuntimeError("rl/ code changed between the launcher's check and the import (a deploy during "
                               "this job's start-up?): " + "; ".join(bad[:6]))
        ref_cmp = None
        if self.rp_rt["ref_check"]:
            bf16 = os.path.join(str(self.config.rp.root), "models_bf16", str(self.config.rp.base))
            if not os.path.exists(os.path.join(bf16, "CONVERT.json")):
                raise RuntimeError(f"no bf16 conversion of the base at {bf16} (src/rp_f32_to_bf16.py, E11)")
            ref_cmp = [r for r in self.actor_rollout_wg.rp_ref_compare(bf16) if r][0]
            if not ref_cmp["identical"]:
                raise RuntimeError(f"the KL reference is not the bf16 conversion of the base: {json.dumps(ref_cmp)[:600]}")
        resumed = int(self.global_steps)
        if resumed > 0 and not any(r.get("kind") in ("full", "light") and int(r.get("step", -1)) == resumed
                                   for r in recs):
            # the earlier job was killed between verl's tracker write and the callback's record
            self._rp_append({"kind": "full" if resumed % L.FULL_EVERY == 0 else "light", "step": resumed,
                             "dir": L.step_dir(self.rp_ckpt_dir, resumed), "repaired": True})
        # the same kill window leaves a complete full save without READY (written after the callback):
        # the tracker names this save, so verl finished it; without READY it would never be evaluated
        ready_repaired = False
        if resumed > 0 and resumed % L.FULL_EVERY == 0 and not os.path.exists(
                os.path.join(L.step_dir(self.rp_ckpt_dir, resumed), "READY")):
            hf = os.path.join(L.step_dir(self.rp_ckpt_dir, resumed), "actor", "huggingface")
            if not (os.path.isdir(hf) and any(f.endswith(".safetensors") for f in os.listdir(hf))):
                raise RuntimeError(f"full save global_step_{resumed} has no HuggingFace export: inspect by hand")
            self._rp_write_ready(resumed, repaired=True)
            ready_repaired = True
        launch_t = os.environ.get("RP_LAUNCH_T_UNIX")          # this incarnation's launch (plan) time: projection start-up
        self._rp_append({"kind": "job_start", "resume_step": resumed, "retry": int(self.rp_rt["retry"]),
                         "scheduler_restart": int(self.rp_rt["restart_count"]) >= 1,
                         "launch_t_unix": float(launch_t) if launch_t else None,
                         "root_cause": str(self.rp_rt["root_cause"] or ""), "decision": decision,
                         "pinned_repaired": pinned, "ready_repaired": ready_repaired,
                         "torn_lines": torn, "probe": probe, "ref_compare": ref_cmp, "code_sha256": code,
                         "pg": [p.get("pg") for p in self._rp_probes_all], "n_workers": len(self._rp_probes_all),
                         "registered": bool(self.rp_rt["registered"]), "rl_seed": self.rp_rl_seed, "lr": self.rp_lr,
                         "host": os.uname().nodename, "seed_rule": L.rp_seed.RULE_VERSION,
                         "light_interval_s": float(self.rp_rt["light_interval_s"]),
                         "stop_after_step": self.rp_rt["stop_after_step"]})
        # the export is complete when READY exists; it is gone on purpose after rp_eval_hook rm-step0
        removed = any(r.get("kind") == "step0_removed" for r in recs)
        if resumed == 0 and self.rp_rt["step0_export"] and not removed:
            compared = any(r.get("kind") == "step0" and (r.get("compare") or {}).get("identical") for r in recs)
            if not os.path.exists(os.path.join(L.step_dir(self.rp_ckpt_dir, 0), "READY")):
                self._rp_step0_export()
            elif not compared:               # an earlier job died between the export and its comparison
                self._rp_step0_export(save=False)

    def _rp_step0_export(self, save=True):
        """E9: the step-0 export goes through the normal save path before the first rollout."""
        assert int(self.global_steps) == 0
        t = time.time()
        if save:
            self._save_checkpoint()
        export = os.path.join(L.step_dir(self.rp_ckpt_dir, 0), "actor", "huggingface")
        from rp_eval_hook import compare_safetensors_dirs
        cmp_ = compare_safetensors_dirs(str(self.config.rp.base_path), export)
        self._rp_append({"kind": "step0", "step": 0, "export": export, "compare": cmp_, "saved_by_this_job": bool(save),
                         "seconds": round(time.time() - t, 1)})
        if not cmp_["identical"]:
            raise RuntimeError(f"step-0 export differs from the base weights: {json.dumps(cmp_)[:600]}")

    # -- saves -----------------------------------------------------------------------------------
    def _save_checkpoint(self):
        step = int(self.global_steps)
        light = bool(self._rp_light_now)
        if not light and not L.is_full_step(step, self.total_training_steps):
            raise RuntimeError(f"full save requested at step {step}")
        if light:
            L.pin_full_saves(self.rp_ckpt_dir)
            prev = self.actor_rollout_wg.rp_set_save_contents(LIGHT_CONTENTS)[0]
        try:
            super()._save_checkpoint()
        finally:
            if light:
                self.actor_rollout_wg.rp_set_save_contents(prev)
        self.rp_policy.note_save(step)
        if not light:
            self._rp_write_ready(step)

    def _rp_write_ready(self, step, repaired=False):
        d = L.step_dir(self.rp_ckpt_dir, step)
        ready = {"run": self.rp_run, "step": int(step), "time": L.now_iso(), "slurm_job": self.rp_rt["job_id"],
                 "export": os.path.join(d, "actor", "huggingface"),
                 "eval_seed": L.rp_seed.eval_seed(self.rp_run, int(step)), "repaired": bool(repaired)}
        tmp = os.path.join(d, "READY.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(ready, f, indent=1)
        os.replace(tmp, os.path.join(d, "READY"))

    def on_step_end(self):
        step, light_s = int(self.global_steps), None
        if self.rp_policy.due(step):
            self._rp_light_now = True
            t = time.time()
            try:
                self._save_checkpoint()
            finally:
                self._rp_light_now = False
            light_s = round(time.time() - t, 2)
        super().on_step_end()
        self._rp_timing_record(step, light_s)

    def _rp_timing_record(self, step, light_s):
        """Per-phase seconds of the step (verl's timing_raw, whitelist L.TIMING_KEYS) and, after the tenth
        step of this job, the E12 projection. Timing only; a failure here never stops the run."""
        try:
            raw = getattr(self, "timing_raw", None) or {}
            rec = {"kind": "timing", "step": int(step),
                   "timing_s": {k: round(float(raw[k]), 3) for k in L.TIMING_KEYS if k in raw},
                   "light_save_s": light_s,
                   "step_wall_s": None if self._rp_step_t0 is None else round(time.time() - self._rp_step_t0, 2)}
            self._rp_append(rec)
            if self._rp_steps_done == 10:
                self._rp_write_projection()
        except Exception as e:  # noqa: BLE001  (bookkeeping only)
            print(f"RP_TIMING_RECORD_FAILED step {step}: {e!r}")

    def _rp_write_projection(self):
        job_dir = self.rp_rt["job_dir"]
        if not job_dir:
            return
        with open(os.path.join(str(self.config.rp.base_path), "config.json"), encoding="utf-8") as f:
            hidden = int(json.load(f)["hidden_size"])
        recs, _ = L.read_records(self.rp_continuity)
        launch_t, rows = None, None
        plan = os.path.join(str(job_dir), "launch_plan.json")
        if os.path.exists(plan):
            with open(plan, encoding="utf-8") as f:
                launch_t = json.load(f).get("planned_t_unix")
        trace = os.path.join(str(job_dir), "gpu_trace.csv")
        if os.path.exists(trace):
            import csv
            with open(trace, newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))
        # Q item 7: this incarnation's own ten steps (never records of two incarnations); the one-off cost comes
        # from the first incarnation of this job id (its job_start record carries its launch time)
        rep = L.g0_projection(recs, self.rp_rt["job_id"], int(self.config.rp.gpus), hidden, rows, launch_t_unix=launch_t,
                              restart_count=int(self.rp_rt["restart_count"]))
        out = os.path.join(str(job_dir), "g0_projection.json")
        L.write_text_atomic(out, json.dumps(rep, indent=1, sort_keys=True) + "\n")
        print(f"RP_G0_PROJECTION written {out} ok={rep.get('ok')}")

    # -- step boundary: planned stop, engineering kill, optimizer probe ----------------------------
    def on_step_begin(self):
        step = int(self.global_steps)
        sa, die = self.rp_rt["stop_after_step"], self.rp_rt["die_at_step"]
        if sa is not None and step > int(sa):
            self._shutdown_dump_executor()
            self._rp_append({"kind": "job_end", "last_step": step - 1, "reason": "stop_after_step"})
            raise RPCleanStop(f"stopped after step {step - 1}")
        # ops/v11/P_SPEC.md D-P2: a stop request (file written by hand) ends the job cleanly at the first step
        # boundary whose previous step has a save of this job (light or full); the run resumes from that save
        stop_file = os.path.join(str(self.config.rp.out), L.STOP_REQUEST_FILE)
        if step > 1 and self.rp_policy.last_save_step == step - 1 and os.path.exists(stop_file):
            self._shutdown_dump_executor()
            self._rp_append({"kind": "job_end", "last_step": step - 1, "reason": "stop_request",
                             "stop_file": stop_file})
            raise RPCleanStop(f"stop request honoured after the save of step {step - 1}")
        if die is not None and step == int(die) + 1 and L.is_eng_run(self.rp_run):
            marker = os.path.join(str(self.config.rp.out), f"DIED_AT_{int(die)}")
            if not os.path.exists(marker):              # die once: the resumed job runs through
                with open(marker, "w", encoding="utf-8") as f:
                    f.write(L.now_iso() + "\n")
                os._exit(137)
        self._rp_fetches = []
        self._rp_step_t0 = time.time()
        self._rp_probe = self._rp_probe_workers()
        if self._rp_probe["sched_updates"] != step - 1:
            raise RuntimeError(f"step {step}: {self._rp_probe['sched_updates']} optimizer updates so far, expected {step - 1}")
        super().on_step_begin()

    def _next_train_batch(self, num_prompts=None):
        batch = super()._next_train_batch(num_prompts)
        idx = batch["index"]
        idx = idx.tolist() if hasattr(idx, "tolist") else list(idx)
        self._rp_fetches.append([int(i) for i in idx])
        return batch

    def _rp_step_stats(self, batch):
        """Mean reward of the step (as verl's critic/score/mean) and counts that need no text."""
        import transfer_queue as tq
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=["rm_scores"])
        scores = data["rm_scores"].sum(dim=1).tolist()
        keep = [not tag.get("is_padding", False) for tag in batch.tags]
        return L.reward_stats(list(batch.keys), scores, keep)

    def step(self, metrics, timing_raw):
        step = int(self.global_steps)
        batch = super().step(metrics, timing_raw)
        if len(self._rp_fetches) != 1 or len(self._rp_fetches[0]) != L.PROMPTS_PER_STEP:
            raise RuntimeError(f"step {step}: {[len(f) for f in self._rp_fetches]} prompts fetched; a refill "
                               f"after a failed group moves the data cursor, the run is void")
        st = self._rp_step_stats(batch)
        if st["n_traj"] != L.PROMPTS_PER_STEP * L.GROUP_SIZE or st["group_sizes"] != [L.GROUP_SIZE]:
            raise RuntimeError(f"step {step}: {st['n_traj']} trajectories in groups of {st['group_sizes']}, expected 64 x 16")
        lr_after = metrics.get("actor/lr")
        rec = L.step_record(self.rp_run, self.rp_rl_seed, step, self._rp_fetches[0], self._rp_probe["lr"],
                            lr_after, st["mean_reward"], sched_updates=self._rp_probe["sched_updates"],
                            n_traj=st["n_traj"], job_id=self.rp_rt["job_id"],
                            restart_count=str(int(self.rp_rt["restart_count"])),
                            extra={"signal_groups": st["signal_groups"], "n_groups": st["n_groups"],
                                   "kl_loss": _num(metrics.get("actor/kl_loss")), "grad_norm": _num(metrics.get("actor/grad_norm")),
                                   "elapsed_s": round(time.time() - self._rp_t0, 1)})
        if not L._close(rec["lr"], L.lr_applied(self.rp_lr, step)):
            raise RuntimeError(f"step {step}: optimizer lr {rec['lr']} is off the frozen schedule {L.lr_applied(self.rp_lr, step)}")
        L.append_record(self.rp_continuity, rec)
        self._rp_steps_done += 1
        return batch

    def fit(self, agent_loop_manager):
        super().fit(agent_loop_manager)
        self._rp_append({"kind": "job_end", "last_step": int(self.global_steps) - 1, "reason": "last_step"})


# ------------------------------------------------------------------------------------------------
# task runner (verl.trainer.main_ppo.TaskRunnerV1 with the trainer class above)
# ------------------------------------------------------------------------------------------------
@ray.remote
class RPTaskRunner:
    def __init__(self):
        self.config, self.trainer, self.agent_loop_manager = None, None, None

    def run(self, config):
        from pprint import pprint

        import transfer_queue as tq

        from verl.trainer.ppo.v1 import AgentLoopManagerTQ
        from verl.utils.logging_utils import configure_verl_logging

        configure_verl_logging()
        config.transfer_queue.enable = True
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)
        self.config = config
        tq.init(config.transfer_queue)
        succeeded = False
        try:
            self.trainer = RPTrainerSync(config=config)
            self.trainer.init()
            self.agent_loop_manager = AgentLoopManagerTQ.create(
                config=config, llm_client=self.trainer.get_llm_client(),
                teacher_client=self.trainer.get_teacher_client(),
                reward_loop_worker_handles=self.trainer.get_reward_handles())
            try:
                self.trainer.fit(self.agent_loop_manager)
            except RPCleanStop as e:
                print(f"RP_CLEAN_STOP: {e}")
            succeeded = True
        finally:
            try:
                tracking = getattr(self.trainer, "logger", None)
                if tracking is not None:
                    tracking.finish(exit_code=0 if succeeded else 1)
            finally:
                tq.close()


@hydra.main(config_path="config", config_name="rp_grpo_gsm8k", version_base=None)
def main(config):
    auto_set_device(config)
    rt = rt_knobs(config)
    check_recipe_invariants(config, rt)
    validate_config(config=config, use_reference_policy=need_reference_policy(config), use_critic=need_critic(config))
    if need_critic(config) or not need_reference_policy(config):
        raise ValueError("the recipe has no critic and needs the reference policy (KL loss)")
    if rt["compose_only"]:
        text = OmegaConf.to_yaml(config, resolve=True)
        if rt["compose_out"]:
            with open(rt["compose_out"], "w", encoding="utf-8") as f:
                f.write(text)
        print(text)
        print("RP_COMPOSE_OK", file=sys.stderr)
        return
    run_ppo(config, task_runner_class=RPTaskRunner)


if __name__ == "__main__":
    # run under the importable module name so that Ray pickles the classes by reference
    from rp_trainer import main as _main
    _main()
