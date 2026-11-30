#!/usr/bin/env python3
"""RouteProgress: all-reduce preflight (single node), run by launch_rl.sh under `timeout 45`
BEFORE any model is loaded.

One process per GPU joins a torch.distributed group (NCCL; `device_id` is passed to
init_process_group), all-reduces a small tensor a few times and checks the sum. A hang or a wrong
sum means the node's GPU / NCCL state is bad: the job stops here instead of after the model load.
With one GPU the check reduces to a CUDA allocation and a matmul on that device.

    rp_preflight.py --gpus N                 (job body)
    rp_preflight.py --gpus 2 --backend gloo  (CPU self-test of this script; no GPU touched)
Exit code 0 = pass. The parent kills its children when the budget (--budget seconds) is exceeded.

PREREG v1.2 W2 (job 611312: rc 124 under `timeout 45` with empty stdout and stderr, stage unknown):
  * every stage is written to stderr at once (flush), by the parent and by each worker, with the seconds since
    this program started: the parent's `import torch`, the CUDA device count, the spawn, and per rank its
    `import torch`, the device, init_process_group, the all-reduce rounds;
  * the first worker error is printed when it arrives, and the parent stops waiting for the others (a rank that
    failed leaves the others blocked in the collective until their own timeout);
  * the budget (38 s, counted from before the parent's `import torch`) and the joins (one shared deadline of 3 s for
    all children, then KILL) add up to 41 s, below the launcher's `timeout 45`, so a wait for the ranks ends with the
    final JSON before the launcher's timeout. The budget is checked in the wait loop only: a stall in the parent's
    own `import torch`, CUDA initialisation or spawn still ends at `timeout 45` without JSON, and the stage lines
    then show where it stopped;
  * the JSON names the ranks that never reported.
"""
import argparse
import json
import os
import queue
import sys
import time

T0 = time.time()


def log(msg):
    print(f"rp_preflight +{time.time() - T0:5.1f}s {msg}", file=sys.stderr, flush=True)


def worker(rank, world, backend, port, rounds, q, t0):
    def wlog(msg):
        print(f"rp_preflight +{time.time() - t0:5.1f}s rank {rank}: {msg}", file=sys.stderr, flush=True)
    try:
        wlog("started")
        import torch
        import torch.distributed as dist
        wlog("import torch done")
        use_gpu = backend == "nccl"
        dev = torch.device(f"cuda:{rank}") if use_gpu else torch.device("cpu")
        os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
        info = {"rank": rank}
        if use_gpu:
            info["gpu"] = torch.cuda.get_device_name(rank)
            info["free_GB"] = round(torch.cuda.mem_get_info(rank)[0] / 2 ** 30, 1)
        x = torch.randn(1024, 1024, device=dev)
        info["matmul_finite"] = bool(torch.isfinite(x @ x).all())
        wlog(f"device {dev} ready, matmul finite={info['matmul_finite']}")
        if world > 1:
            import datetime
            kw = {"device_id": dev} if use_gpu else {}
            dist.init_process_group(backend=backend, rank=rank, world_size=world,
                                    timeout=datetime.timedelta(seconds=30), **kw)
            wlog("init_process_group done")
            ok = True
            for r in range(rounds):
                t = torch.full((1 << 16,), float(rank + 1 + r), device=dev)
                dist.all_reduce(t)
                want = sum(i + 1 + r for i in range(world))
                ok = ok and bool((t == want).all())
            info["all_reduce_ok"] = ok
            wlog(f"{rounds} all-reduce rounds done, ok={ok}")
            dist.destroy_process_group()
        else:
            info["all_reduce_ok"] = True
        q.put(info)
    except Exception as e:  # reported to the parent, which fails the preflight
        wlog(f"ERROR {e!r}")
        q.put({"rank": rank, "error": repr(e)})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", type=int, required=True)
    ap.add_argument("--backend", default="nccl", choices=["nccl", "gloo"])
    ap.add_argument("--budget", type=float, default=38.0,
                    help="seconds from this program's start to the end of the wait; + --join-s stays below the "
                         "launcher's `timeout 45`")
    ap.add_argument("--join-s", type=float, default=3.0, help="one deadline for joining all children, then KILL")
    ap.add_argument("--rounds", type=int, default=5)
    a = ap.parse_args(argv)
    t0 = T0
    log(f"start pid={os.getpid()} gpus={a.gpus} backend={a.backend} budget={a.budget:.0f}s join={a.join_s:.0f}s "
        f"python={sys.executable}")
    import socket

    import torch
    import torch.multiprocessing as mp
    log(f"import torch {torch.__version__} done")
    if a.backend == "nccl":
        n = torch.cuda.device_count() if torch.cuda.is_available() else 0
        log(f"CUDA: {n} visible devices")
        if n < a.gpus:
            print(json.dumps({"ok": False, "error": f"{n} visible GPUs, {a.gpus} needed"}))
            return 2
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(r, a.gpus, a.backend, port, a.rounds, q, t0)) for r in range(a.gpus)]
    for p in procs:
        p.start()
    log(f"{a.gpus} worker(s) spawned: pids {[p.pid for p in procs]}")
    results, failed = [], False
    try:
        while len(results) < a.gpus and time.time() - t0 < a.budget:
            try:
                r = q.get(timeout=0.5)
            except queue.Empty:
                if all(not p.is_alive() for p in procs) and q.empty():
                    log("every worker has exited")
                    break
                continue
            results.append(r)
            if "error" in r:
                log(f"rank {r.get('rank')} reported an error, not waiting for the others: {r['error']}")
                failed = True
                break
            log(f"rank {r.get('rank')} reported ({len(results)} of {a.gpus})")
        if len(results) < a.gpus and not failed:
            log(f"wait ended after {time.time() - t0:.1f}s with {len(results)} of {a.gpus} ranks reported")
    finally:
        deadline = time.time() + a.join_s
        for p in procs:
            p.join(timeout=max(0.0, deadline - time.time()))
        killed = [p.pid for p in procs if p.is_alive()]
        for p in procs:
            if p.is_alive():
                p.kill()
        if killed:
            log(f"killed children still alive after the join deadline: {killed}")
    ok = (len(results) == a.gpus and all(r.get("all_reduce_ok") and r.get("matmul_finite") for r in results))
    seen = {r.get("rank") for r in results}
    print(json.dumps({"ok": ok, "gpus": a.gpus, "backend": a.backend, "seconds": round(time.time() - t0, 1),
                      "missing_ranks": [r for r in range(a.gpus) if r not in seen],
                      "results": sorted(results, key=lambda r: r.get("rank", -1))}), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
