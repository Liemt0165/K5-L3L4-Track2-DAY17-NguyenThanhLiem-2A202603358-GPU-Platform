"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Scale on queue backlog + estimated arrival rate, accounting for starting workers and cold-start hysteresis."""
    cap = max(1.0, obs.capacity)
    current = obs.ready + obs.starting

    prev_t = mem.get("prev_t")
    prev_w = mem.get("prev_w", 0)
    if prev_t is None:
        arr_est = float(obs.running)
        ema_arr = arr_est
    else:
        dt = max(1.0, obs.t - prev_t)
        arr_est = max(0.0, obs.running + (obs.waiting - prev_w) / dt)
        ema_arr = 0.6 * arr_est + 0.4 * mem.get("ema_arr", arr_est)

    mem["prev_t"] = obs.t
    mem["prev_w"] = obs.waiting
    mem["ema_arr"] = ema_arr

    # Workers needed for incoming arrival rate (target ~85% utilization) + draining backlog
    drain_horizon = max(float(DECIDE_EVERY), 0.4 * obs.cold_s)
    demand_rate = max(ema_arr, arr_est) + (obs.waiting / drain_horizon if obs.waiting > 0 else 0.0)
    need = max(MIN_WORKERS, min(MAX_WORKERS, math.ceil(demand_rate / (cap * 0.85))))

    # Never scale down while tasks are still waiting in queue
    if obs.waiting > 0:
        need = max(need, current)

    # Scale-down hysteresis: keep recent peak recommendation over a cooldown window
    window = max(15.0, min(30.0, obs.cold_s))
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, need))
    hist = [(t, d) for t, d in hist if obs.t - t <= window]
    mem["recs"] = hist

    if need < current:
        # Also avoid cancelling starting workers immediately during an active ramp/queue
        need = max(need, max(d for _, d in hist))

    return max(MIN_WORKERS, min(MAX_WORKERS, need))


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
