"""PeakShift lab: exact small-model study of proactive peak-shaving admission.

Model (defined by this lab, not a reproduction of any paper's system):
- Time is discrete slots. Each agent job has an arrival slot and a memory
  profile: a tuple of integer memory units, one per slot of its duration.
- Admission control may only shift a job's start slot later (no preemption,
  except in the explicit preemption oracle). A job occupies its profile
  contiguously from its start.
- Peak = maximum total memory over slots; delay = sum(start - arrival);
  OOM at budget B means peak > B.
- Policies: unscheduled, reactive (sees only the current slot), proactive
  (reserves the predicted profile), static (reserves predicted peak for the
  whole duration), and exact oracles by branch-and-bound / enumeration.
All census averages are exact Fractions. Standard library only.
"""
from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations, product


class Job:
    __slots__ = ("arrival", "profile")

    def __init__(self, arrival, profile):
        if arrival < 0:
            raise ValueError("arrival must be >= 0")
        profile = tuple(profile)
        if not profile or any(m <= 0 for m in profile):
            raise ValueError("profile must be non-empty positive memory units")
        self.arrival = arrival
        self.profile = profile

    def __repr__(self):
        return f"Job({self.arrival}, {self.profile})"


def load_profile(jobs, starts):
    load = {}
    for job, s in zip(jobs, starts):
        for k, m in enumerate(job.profile):
            load[s + k] = load.get(s + k, 0) + m
    return load


def peak(jobs, starts):
    load = load_profile(jobs, starts)
    return max(load.values()) if load else 0


def total_delay(jobs, starts):
    return sum(s - job.arrival for job, s in zip(jobs, starts))


def makespan(jobs, starts):
    return max(s + len(job.profile) for job, s in zip(jobs, starts))


def unscheduled(jobs):
    return [job.arrival for job in jobs]


def reactive(jobs, budget):
    """Admit at the earliest slot whose *current* load fits the job's first
    slot. Later bursts are invisible at admission time and can OOM."""
    starts = [None] * len(jobs)
    load = {}
    for i in sorted(range(len(jobs)), key=lambda i: (jobs[i].arrival, i)):
        job = jobs[i]
        s = job.arrival
        while load.get(s, 0) + job.profile[0] > budget and load.get(s, 0) > 0:
            s += 1
        starts[i] = s
        for k, m in enumerate(job.profile):
            load[s + k] = load.get(s + k, 0) + m
    return starts


def proactive(jobs, budget, order=None, predicted=None, reserve_peak=False,
              init_load=None, init_starts=None):
    """Greedy earliest-start admission reserving the predicted profile
    (elastic), or the predicted peak for the whole duration (static)."""
    starts = list(init_starts) if init_starts is not None else [None] * len(jobs)
    load = dict(init_load or {})
    if order is None:
        order = sorted(range(len(jobs)), key=lambda i: (jobs[i].arrival, i))
    for i in order:
        if starts[i] is not None:
            continue
        job = jobs[i]
        pp = predicted[i] if predicted is not None else job.profile
        vals = [max(pp)] * len(pp) if reserve_peak else list(pp)
        s = job.arrival
        while not (
            all(load.get(s + k, 0) + vals[k] <= budget for k in range(len(vals)))
            or (max(vals) > budget
                and all(load.get(s + k, 0) == 0 for k in range(len(vals))))
        ):
            s += 1
        starts[i] = s
        for k, v in enumerate(vals):
            load[s + k] = load.get(s + k, 0) + v
    return starts


def static(jobs, budget, order=None, predicted=None):
    return proactive(jobs, budget, order=order, predicted=predicted,
                     reserve_peak=True)


def oracle_min_delay(jobs, budget, max_start=12):
    """Exact minimum total delay subject to peak <= budget (branch & bound).
    Returns (delay, starts) or None if infeasible within max_start."""
    best = [None, None]
    load = {}
    starts = [None] * len(jobs)
    order = sorted(range(len(jobs)), key=lambda i: (jobs[i].arrival, i))

    def rec(idx, delay_so_far):
        if best[0] is not None and delay_so_far >= best[0]:
            return
        if idx == len(order):
            best[0] = delay_so_far
            best[1] = list(starts)
            return
        i = order[idx]
        job = jobs[i]
        for s in range(job.arrival, max_start + 1):
            d = delay_so_far + (s - job.arrival)
            if best[0] is not None and d >= best[0]:
                break
            if all(load.get(s + k, 0) + m <= budget
                   for k, m in enumerate(job.profile)):
                for k, m in enumerate(job.profile):
                    load[s + k] = load.get(s + k, 0) + m
                starts[i] = s
                rec(idx + 1, d)
                starts[i] = None
                for k, m in enumerate(job.profile):
                    load[s + k] -= m

    rec(0, 0)
    if best[0] is None:
        return None
    return best[0], best[1]


def oracle_pareto(jobs, max_start=8):
    """Exact Pareto frontier of (peak, delay): list sorted by peak."""
    points = set()
    for starts in product(*[range(j.arrival, max_start + 1) for j in jobs]):
        points.add((peak(jobs, starts), total_delay(jobs, starts)))
    frontier = []
    best_delay = None
    for p, d in sorted(points):
        if best_delay is None or d < best_delay:
            frontier.append((p, d))
            best_delay = d
    return frontier


def best_order_delay(jobs, budget, predicted=None):
    return min(total_delay(jobs, proactive(jobs, budget, order=list(o),
                                            predicted=predicted))
               for o in permutations(range(len(jobs))))


def worst_order_delay(jobs, budget, predicted=None):
    return max(total_delay(jobs, proactive(jobs, budget, order=list(o),
                                            predicted=predicted))
               for o in permutations(range(len(jobs))))


def predict_magnitude(profile, err, margin=0):
    """Predicted profile when burst slots (above the profile minimum) are
    mis-estimated by err, plus an optional safety margin."""
    base = min(profile)
    return tuple(max(1, m + err + margin) if m > base else m for m in profile)


def predict_timing_shift(profile, shift):
    """Predicted profile with the burst slot shifted (wrapping)."""
    base = min(profile)
    pos = max(range(len(profile)), key=lambda k: profile[k])
    out = [base] * len(profile)
    out[(pos + shift) % len(profile)] = profile[pos]
    return tuple(out)


def burst_profiles(bursts=(2, 4), duration=3, base=1):
    profs = []
    for burst in bursts:
        for pos in range(duration):
            p = [base] * duration
            p[pos] += burst
            profs.append(tuple(p))
    return profs


def census(n=4, bursts=(2, 4), duration=3, base=1):
    """All ordered n-tuples of burst profiles, arrival 0."""
    profs = burst_profiles(bursts, duration, base)
    for combo in product(profs, repeat=n):
        yield [Job(0, p) for p in combo]


def summarize(rows):
    """rows: list of dicts of ints -> dict of exact Fraction means."""
    tot = len(rows)
    keys = rows[0].keys()
    return {k: Fraction(sum(r[k] for r in rows), tot) for k in keys}


def policy_row(jobs, starts, budget):
    p = peak(jobs, starts)
    return {"peak": p, "delay": total_delay(jobs, starts),
            "oom": int(p > budget), "makespan": makespan(jobs, starts)}


def preempt_oracle_makespan(jobs, budget, horizon=8):
    """Exact min makespan when each job's slots may be interleaved with idle
    gaps (memory 0 while paused), slots kept in profile order."""
    options = []
    for job in jobs:
        options.append(list(combinations(range(job.arrival, horizon),
                                         len(job.profile))))
    best = None
    for assign in product(*options):
        load = {}
        ok = True
        for job, slots in zip(jobs, assign):
            for k, t in enumerate(slots):
                load[t] = load.get(t, 0) + job.profile[k]
                if load[t] > budget:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            mk = max(max(s) for s in assign) + 1
            if best is None or mk < best:
                best = mk
    return best


def nonpreempt_oracle_makespan(jobs, budget, max_start=8):
    best = None
    for starts in product(*[range(j.arrival, max_start + 1) for j in jobs]):
        if peak(jobs, starts) <= budget:
            mk = makespan(jobs, starts)
            if best is None or mk < best:
                best = mk
    return best
