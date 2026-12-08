"""Does an inter-node RCCL all-reduce captured in a HIP graph hang at some sizes?

With CUDA graphs the 2-node server hung on a 51-token prefill (graph size 56) while sizes
1, 8 and 32 ran; py-spy showed every worker idle and rank 0 waiting on the step's GPU
event. This replays, per token count, one all-reduce of [tokens, 6144] bf16 (the TP
all-reduce after attention and MoE) eagerly and then inside a captured graph, on all
ranks of a 2-node job. A replay that takes over WATCHDOG seconds is reported as a hang.

    srun --ntasks-per-node=8 ... python graph_allreduce_check.py   (graph_allreduce_check.sh)
"""

import os
import sys
import threading
import time

import torch
import torch.distributed as dist

WATCHDOG = 90
SIZES = [1, 8, 16, 32, 40, 48, 56, 64, 128, 256, 512]


def async_copy_replays(keep, step, rank):
    """ASYNC_COPY=1: replay as vLLM's async scheduling does. The main thread never waits
    for the step it just launched: it launches step i+1 and then waits for step i's
    output. A worker thread copies each step's output to pinned host memory on a separate
    stream after an event and blocks in Event.synchronize (WorkerAsyncOutputCopy). Each
    step replays the graphs of a random size (same sequence on every rank)."""
    import concurrent.futures
    import random

    reps = int(os.environ.get("REPLAYS", "300"))
    copy_stream = torch.cuda.Stream()
    host = torch.empty((2, 64), dtype=torch.bfloat16, pin_memory=True)
    pool = concurrent.futures.ThreadPoolExecutor(1)

    rng = random.Random(0)
    # H2D=1: inputs come from pinned host memory, non_blocking, as vLLM's prepare_inputs
    # copies the next step's tokens and positions while the previous step still runs.
    h2d = os.environ.get("H2D") == "1"
    pinned = {k[0]: k[1].cpu().pin_memory() for k in keep} if h2d else {}

    def copy_out(i, ev, bufs):
        with torch.cuda.stream(copy_stream):
            copy_stream.wait_event(ev)
            host[i % 2].copy_(bufs[-1][0, :64], non_blocking=True)
            done = torch.cuda.Event()
            done.record(copy_stream)
        done.synchronize()
        return float(host[i % 2][0])

    prev = None
    t0 = time.time()
    for i in range(reps):
        n, x, bufs, graphs = keep[rng.randrange(len(keep))]
        step(f"async replay {n} #{i}")
        for buf, g in zip(bufs, graphs):
            buf.copy_(pinned[n] if h2d else x, non_blocking=h2d)
            g.replay()
        ev = torch.cuda.Event()
        ev.record()
        fut = pool.submit(copy_out, i, ev, bufs)
        if rank == 0 and i % 2000 == 0:
            print(f"  async step {i}", flush=True)
        if prev is not None:
            prev.result()
        prev = fut
    prev.result()
    torch.cuda.synchronize()
    if rank == 0:
        print(f"async copy over sizes {[k[0] for k in keep]}: {reps} steps ok, "
              f"{1e6 * (time.time() - t0) / reps:8.0f} us/step", flush=True)


def main():
    rank, world = int(os.environ["SLURM_PROCID"]), int(os.environ["SLURM_NTASKS"])
    local = int(os.environ["SLURM_LOCALID"]) % torch.cuda.device_count()
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", rank=rank, world_size=world,
                            device_id=torch.device("cuda", local))
    state = {"what": "start", "t": time.time()}

    def watchdog():
        while True:
            time.sleep(5)
            if state["what"] != "done" and time.time() - state["t"] > WATCHDOG:
                print(f"rank {rank}: HANG in {state['what']} ({WATCHDOG} s)", flush=True)
                os._exit(3)

    threading.Thread(target=watchdog, daemon=True).start()

    def step(what):
        state.update(what=what, t=time.time())

    # AR=pynccl: vLLM's PyNcclCommunicator (the server's only TP all-reduce backend,
    # out of place) instead of torch's c10d NCCL.
    if os.environ.get("AR", "c10d") == "pynccl":
        from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

        comm = PyNcclCommunicator(dist.new_group(backend="gloo"),
                                  device=torch.device("cuda", local))
        comm.disabled = False

        def all_reduce(t):
            t.copy_(comm.all_reduce(t))
    else:
        all_reduce = dist.all_reduce
    if rank == 0:
        print("all-reduce:", os.environ.get("AR", "c10d"), flush=True)
    stream = torch.cuda.Stream()
    # ASYNC_COPY=1: also replay with an output-copy thread, as async scheduling does.
    # GRAPHS=N: per size, N separately captured graphs of one all-reduce each, replayed in
    # turn with an eager kernel between them, as the breakable-graph server does (one
    # segment per layer half, attention eager in between, ~73 segments x every size).
    graphs_per_size = int(os.environ.get("GRAPHS", "1"))
    sizes = [int(v) for v in os.environ["SIZES"].split(",")] if "SIZES" in os.environ else SIZES
    ars = int(os.environ.get("ARS", "1"))
    keep = []  # graphs of earlier sizes stay alive, as the server keeps every size's
    for n in sizes:
        x = torch.full((n, 6144), float(rank + 1), dtype=torch.bfloat16, device="cuda")
        want = world * (world + 1) / 2
        step(f"eager {n}")
        y = x.clone()
        all_reduce(y)
        torch.cuda.synchronize()
        ok_eager = bool((y == want).all())
        step(f"capture {n}")
        bufs, graphs = [], []
        for _ in range(graphs_per_size):
            g = torch.cuda.CUDAGraph()
            buf = x.clone()
            with torch.cuda.stream(stream):
                all_reduce(buf)  # warm the communicator on the capture stream
            torch.cuda.synchronize()
            with torch.cuda.graph(g, stream=stream):
                for _ in range(ars):  # ARS=146: one FULL decode graph's all-reduces
                    all_reduce(buf)
            bufs.append(buf)
            graphs.append(g)
        keep.append((n, x, bufs, graphs))
        t0 = time.time()
        for i in range(20):
            step(f"replay {n} #{i}")
            for buf, g in zip(bufs, graphs):
                buf.copy_(x)  # eager work between graph segments
                g.replay()
            torch.cuda.synchronize()
        ok_graph = all(bool((b == want).all()) for b in bufs) if ars == 1 else None
        if rank == 0:
            print(f"tokens {n:4d} ({n * 6144 * 2 / 1024:7.0f} KiB) x {graphs_per_size} graphs: "
                  f"eager ok={ok_eager} graph ok={ok_graph} "
                  f"{1e6 * (time.time() - t0) / 20 / graphs_per_size:8.0f} us/replay",
                  flush=True)
        dist.barrier()
    if os.environ.get("ASYNC_COPY") == "1":
        async_copy_replays(keep, step, rank)
        dist.barrier()
    state["what"] = "done"  # the watchdog ignores teardown
    if rank == 0:
        print("GRAPH ALLREDUCE OK", flush=True)
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
