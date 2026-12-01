"""Bonus S2 (Stretch): torch.distributed (gloo, CPU) all-reduce vs ring formula 2(N-1)/N * S / B."""
from __future__ import annotations

import os

os.environ.setdefault("USE_LIBUV", "0")
os.environ.setdefault("GLOO_SOCKET_IFNAME", "Loopback Pseudo-Interface 1")

import json
import socket
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "results" / "s2" / "bonus_allreduce.json"

SIZES_MB = [4, 16, 64, 128]
WORLD_SIZES = [2, 3, 4]
WARMUP_ITERS = 2
TIMED_ITERS = 6


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _worker(rank: int, world_size: int, store_path: str, sizes_mb: list[int], q) -> None:
    store = dist.FileStore(store_path, world_size)
    dist.init_process_group(
        backend="gloo",
        store=store,
        rank=rank,
        world_size=world_size,
    )
    try:
        per_size = {}
        for mb in sizes_mb:
            numel = (mb * 1024 * 1024) // 4  # float32 = 4 bytes
            tensor = torch.ones(numel, dtype=torch.float32)

            for _ in range(WARMUP_ITERS):
                tensor.fill_(float(rank + 1))
                dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            dist.barrier()

            times_s = []
            for _ in range(TIMED_ITERS):
                tensor.fill_(float(rank + 1))
                dist.barrier()
                t0 = time.perf_counter()
                dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
                times_s.append(time.perf_counter() - t0)

            expected = float(world_size * (world_size + 1) // 2)
            assert abs(float(tensor[0].item()) - expected) < 1e-3
            per_size[str(mb)] = {
                "median_ms": statistics.median(times_s) * 1000.0,
                "min_ms": min(times_s) * 1000.0,
                "all_ms": [round(t * 1000.0, 3) for t in times_s],
            }
        if rank == 0:
            q.put(per_size)
    finally:
        dist.destroy_process_group()


def main() -> None:
    import tempfile

    ctx = mp.get_context("spawn")
    measured = {}
    with tempfile.TemporaryDirectory() as tmp:
        for n in WORLD_SIZES:
            store_path = str(Path(tmp) / f"store_n{n}")
            q = ctx.Queue()
            mp.spawn(_worker, args=(n, store_path, SIZES_MB, q), nprocs=n, join=True)
            measured[str(n)] = q.get()

    # Estimate effective per-link bandwidth B (MB/s and GB/s) at largest size S=128 MB
    b_estimates_mb_s = []
    for n in WORLD_SIZES:
        t_s = measured[str(n)]["128"]["median_ms"] / 1000.0
        factor = 2.0 * (n - 1) / n
        b_estimates_mb_s.append(factor * 128.0 / t_s)
    b_eff_mb_s = statistics.mean(b_estimates_mb_s)

    rows = []
    for mb in SIZES_MB:
        for n in WORLD_SIZES:
            meas_ms = measured[str(n)][str(mb)]["median_ms"]
            ring_ms = (2.0 * (n - 1) / n) * (mb / b_eff_mb_s) * 1000.0
            rows.append({
                "size_mb": mb,
                "n": n,
                "ring_factor": round(2.0 * (n - 1) / n, 4),
                "measured_ms": round(meas_ms, 3),
                "ring_pred_ms": round(ring_ms, 3),
                "ratio_meas_to_ring": round(meas_ms / ring_ms, 3),
                "eff_alg_bw_gb_s": round((mb / 1024.0) / (meas_ms / 1000.0), 3),
            })

    payload = {
        "backend": "gloo",
        "device": "cpu",
        "torch": torch.__version__,
        "b_eff_mb_s": round(b_eff_mb_s, 2),
        "b_eff_gb_s": round(b_eff_mb_s / 1024.0, 3),
        "rows": rows,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Estimated effective ring bandwidth B = {b_eff_mb_s:.1f} MB/s ({b_eff_mb_s / 1024:.2f} GB/s)")
    print(f"{'Size(MB)':>8} {'N':>3} {'2(N-1)/N':>9} {'Meas(ms)':>10} {'Ring(ms)':>10} {'Meas/Ring':>10}")
    for r in rows:
        print(f"{r['size_mb']:8d} {r['n']:3d} {r['ring_factor']:9.3f} {r['measured_ms']:10.2f} {r['ring_pred_ms']:10.2f} {r['ratio_meas_to_ring']:10.2f}x")


if __name__ == "__main__":
    main()
