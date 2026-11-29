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
"""
import argparse
import json
import os
import sys
import time


def worker(rank, world, backend, port, rounds, q):
    try:
        import torch
        import torch.distributed as dist
        use_gpu = backend == "nccl"
        dev = torch.device(f"cuda:{rank}") if use_gpu else torch.device("cpu")
        os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
        info = {"rank": rank}
        if use_gpu:
            info["gpu"] = torch.cuda.get_device_name(rank)
            info["free_GB"] = round(torch.cuda.mem_get_info(rank)[0] / 2 ** 30, 1)
        x = torch.randn(1024, 1024, device=dev)
        info["matmul_finite"] = bool(torch.isfinite(x @ x).all())
        if world > 1:
            import datetime
            kw = {"device_id": dev} if use_gpu else {}
            dist.init_process_group(backend=backend, rank=rank, world_size=world,
                                    timeout=datetime.timedelta(seconds=30), **kw)
            ok = True
            for r in range(rounds):
                t = torch.full((1 << 16,), float(rank + 1 + r), device=dev)
                dist.all_reduce(t)
                want = sum(i + 1 + r for i in range(world))
                ok = ok and bool((t == want).all())
            info["all_reduce_ok"] = ok
            dist.destroy_process_group()
        else:
            info["all_reduce_ok"] = True
        q.put(info)
    except Exception as e:  # reported to the parent, which fails the preflight
        q.put({"rank": rank, "error": repr(e)})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", type=int, required=True)
    ap.add_argument("--backend", default="nccl", choices=["nccl", "gloo"])
    ap.add_argument("--budget", type=float, default=40.0, help="seconds; the launcher adds `timeout 45`")
    ap.add_argument("--rounds", type=int, default=5)
    a = ap.parse_args(argv)
    t0 = time.time()
    import socket

    import torch
    import torch.multiprocessing as mp
    if a.backend == "nccl":
        n = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if n < a.gpus:
            print(json.dumps({"ok": False, "error": f"{n} visible GPUs, {a.gpus} needed"}))
            return 2
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(r, a.gpus, a.backend, port, a.rounds, q)) for r in range(a.gpus)]
    for p in procs:
        p.start()
    results = []
    try:
        while len(results) < a.gpus and time.time() - t0 < a.budget:
            try:
                results.append(q.get(timeout=0.5))
            except Exception:
                if all(not p.is_alive() for p in procs) and q.empty():
                    break
    finally:
        for p in procs:
            p.join(timeout=2)
            if p.is_alive():
                p.kill()
    ok = (len(results) == a.gpus and all(r.get("all_reduce_ok") and r.get("matmul_finite") for r in results))
    print(json.dumps({"ok": ok, "gpus": a.gpus, "backend": a.backend, "seconds": round(time.time() - t0, 1),
                      "results": sorted(results, key=lambda r: r.get("rank", -1))}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
