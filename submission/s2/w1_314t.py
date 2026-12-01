"""Bonus S2 (Stretch): Compare W1 pure-Python CPU-bound threads on Python 3.12 (GIL) vs 3.14t (free-threaded)."""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

W1_STEPS = 800_000
N_TASKS = 16
N_WORKERS = 8


def w1_route_cost(seed: int, steps: int = W1_STEPS) -> int:
    x, acc = seed or 1, 0
    for _ in range(steps):
        x = (1103515245 * x + 12345) & 0x7FFFFFFF
        acc += (x % 97) * (x % 13)
    return acc


def measure(mode: str) -> float:
    tasks = [i + 1 for i in range(N_TASKS)]
    t0 = time.perf_counter()
    if mode == "sequential":
        out = [w1_route_cost(s) for s in tasks]
    elif mode == "threads":
        with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
            out = list(ex.map(w1_route_cost, tasks))
    else:
        raise ValueError(mode)
    dt = time.perf_counter() - t0
    assert len(out) == N_TASKS
    return dt


def main() -> None:
    gil_fn = getattr(sys, "_is_gil_enabled", None)
    gil_enabled = gil_fn() if callable(gil_fn) else True
    seq_s = measure("sequential")
    thr_s = measure("threads")
    res = {
        "python": sys.version.split()[0],
        "gil_enabled": bool(gil_enabled),
        "n_tasks": N_TASKS,
        "n_workers": N_WORKERS,
        "sequential_s": round(seq_s, 4),
        "threads_s": round(thr_s, 4),
        "speedup": round(seq_s / thr_s, 3),
    }
    print(json.dumps(res))
    if len(sys.argv) > 1:
        Path(sys.argv[1]).parent.mkdir(parents=True, exist_ok=True)
        Path(sys.argv[1]).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
