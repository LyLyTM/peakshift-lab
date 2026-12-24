"""Benchmarks for peakshift-lab. Run: python3 -m benchmarks.bench"""
from collections import Counter
from fractions import Fraction
from itertools import product
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from peakshiftlab.core import (  # noqa: E402
    Job, best_order_delay, census, load_profile, makespan, nonpreempt_oracle_makespan,
    oracle_min_delay, peak, policy_row, predict_magnitude, predict_timing_shift,
    preempt_oracle_makespan, proactive, reactive, static, summarize, total_delay,
    unscheduled, worst_order_delay,
)


def fmt(fr):
    return f"{fr} ({float(fr):.4f})"


def table1():
    print("== 1. Census n=4 (1296 ordered profile tuples), policy means by budget ==")
    jobs_list = list(census())
    for budget in (6, 8, 10, 12):
        for name, fn in [("unscheduled", lambda j: unscheduled(j)),
                         ("reactive", lambda j: reactive(j, budget)),
                         ("proactive", lambda j: proactive(j, budget)),
                         ("static", lambda j: static(j, budget))]:
            rows = [policy_row(j, fn(j), budget) for j in jobs_list]
            s = summarize(rows)
            print(f"B={budget} {name:12s} peak={fmt(s['peak'])} delay={fmt(s['delay'])} "
                  f"oom={fmt(s['oom'])} makespan={fmt(s['makespan'])}")


def table2():
    print("\n== 2. Proactive greedy vs exact oracle (min delay, peak<=B) ==")
    jobs_list = list(census())
    for budget in (6, 8):
        cnt = Counter()
        for jobs in jobs_list:
            od, _ = oracle_min_delay(jobs, budget)
            pd = total_delay(jobs, proactive(jobs, budget))
            cnt["oracle"] += od
            cnt["proactive"] += pd
            cnt["optimal"] += int(pd == od)
            cnt["gap_ge2"] += int(pd - od >= 2)
        tot = len(jobs_list)
        print(f"B={budget} oracle_delay={fmt(Fraction(cnt['oracle'], tot))} "
              f"proactive_delay={fmt(Fraction(cnt['proactive'], tot))} "
              f"gap={fmt(Fraction(cnt['proactive'] - cnt['oracle'], tot))} "
              f"optimal={cnt['optimal']}/{tot} gap>=2: {cnt['gap_ge2']}/{tot}")


def table3():
    print("\n== 3. Admission order matters (mean delay) ==")
    jobs_list = list(census())
    for budget in (6, 8):
        cnt = Counter()
        for jobs in jobs_list:
            profs = [j.profile for j in jobs]
            orders = {
                "arrival": list(range(4)),
                "burst_desc": sorted(range(4), key=lambda i: (-max(profs[i]), i)),
                "burst_asc": sorted(range(4), key=lambda i: (max(profs[i]), i)),
                "burst_pos_asc": sorted(
                    range(4),
                    key=lambda i: (max(range(3), key=lambda k: profs[i][k]), i)),
            }
            for name, order in orders.items():
                cnt[name] += total_delay(jobs, proactive(jobs, budget, order=order))
            cnt["best_order"] += best_order_delay(jobs, budget)
            cnt["worst_order"] += worst_order_delay(jobs, budget)
        tot = len(jobs_list)
        print(f"B={budget} " + " ".join(
            f"{k}={fmt(Fraction(v, tot))}" for k, v in cnt.items()))


def table4():
    print("\n== 4. Burst-magnitude prediction error (B=8, census) ==")
    jobs_list = list(census())
    for err in (-4, -2, -1, 0, 1, 2, 4):
        for name, reserve in [("proactive", False), ("static", True)]:
            rows = []
            for jobs in jobs_list:
                pred = [predict_magnitude(j.profile, err) for j in jobs]
                st = proactive(jobs, 8, predicted=pred, reserve_peak=reserve)
                rows.append(policy_row(jobs, st, 8))
            s = summarize(rows)
            print(f"err={err:+d} {name:10s} peak={fmt(s['peak'])} "
                  f"delay={fmt(s['delay'])} oom={fmt(s['oom'])}")


def table5():
    print("\n== 5. Burst-timing prediction error (B=8, census) ==")
    jobs_list = list(census())
    for shift in (-1, 0, 1):
        rows = []
        for jobs in jobs_list:
            pred = [predict_timing_shift(j.profile, shift) for j in jobs]
            rows.append(policy_row(jobs, proactive(jobs, 8, predicted=pred), 8))
        s = summarize(rows)
        print(f"shift={shift:+d} peak={fmt(s['peak'])} delay={fmt(s['delay'])} "
              f"oom={fmt(s['oom'])}")


def table6():
    print("\n== 6. Safety margin under iid magnitude error U{-2,-1,0,1} ==")
    combo = [tuple(5 if k == i % 3 else 1 for k in range(3)) for i in range(4)]
    jobs = [Job(0, p) for p in combo]
    for margin in range(5):
        rows = []
        for errs in product((-2, -1, 0, 1), repeat=4):
            pred = [predict_magnitude(p, e, margin) for p, e in zip(combo, errs)]
            rows.append(policy_row(jobs, proactive(jobs, 8, predicted=pred), 8))
        s = summarize(rows)
        print(f"margin={margin} peak={fmt(s['peak'])} delay={fmt(s['delay'])} "
              f"oom={fmt(s['oom'])}")


def table7():
    print("\n== 7. Burst synchronisation / position asymmetry (n=6, burst=4, B=10) ==")
    cases = [(f"all burst slot {pos}",
              [tuple(5 if k == pos else 1 for k in range(3))] * 6) for pos in range(3)]
    cases.append(("staggered slots",
                  [tuple(5 if k == i % 3 else 1 for k in range(3)) for i in range(6)]))
    for name, combo in cases:
        jobs = [Job(0, p) for p in combo]
        for pname, st in [("unscheduled", unscheduled(jobs)),
                          ("proactive", proactive(jobs, 10)),
                          ("static", static(jobs, 10))]:
            print(f"{name:18s} {pname:12s} peak={peak(jobs, st)} "
                  f"delay={total_delay(jobs, st)} makespan={makespan(jobs, st)}")


def table8():
    print("\n== 8. Runtime feedback (common error) + capacity + arrival spread ==")
    base = [tuple(5 if k == i % 3 else 1 for k in range(3)) for i in range(6)]
    jobs = [Job(0, base[0]), Job(0, base[1])] + [Job(3, p) for p in base[2:]]
    for err in (-2, -1, 0, 1, 2):
        pred = [predict_magnitude(p, err) for p in base]
        nofb = proactive(jobs, 8, predicted=pred)
        st1 = proactive(jobs[:2], 8, predicted=pred[:2])
        load = load_profile(jobs[:2], st1)
        fb = proactive(jobs, 8, predicted=base, init_load=load,
                       init_starts=st1 + [None] * 4)
        print(f"err={err:+d} no-feedback peak={peak(jobs, nofb)} "
              f"delay={total_delay(jobs, nofb)} | feedback peak={peak(jobs, fb)} "
              f"delay={total_delay(jobs, fb)}")
    for n in (4, 6, 8, 10, 12, 14):
        combo = [tuple(5 if k == i % 3 else 1 for k in range(3)) for i in range(n)]
        jj = [Job(0, p) for p in combo]
        st = proactive(jj, 10)
        print(f"capacity n={n} unscheduled_peak={peak(jj, unscheduled(jj))} "
              f"proactive_peak={peak(jj, st)} delay/job="
              f"{fmt(Fraction(total_delay(jj, st), n))} makespan={makespan(jj, st)}")
    for d in range(5):
        jj = [Job(i * d, (5, 1, 1)) for i in range(6)]
        st = proactive(jj, 10)
        print(f"arrival spread d={d} unscheduled_peak={peak(jj, unscheduled(jj))} "
              f"proactive_peak={peak(jj, st)} delay={total_delay(jj, st)}")


def table9():
    print("\n== 9. Preemption oracle + base-memory effect ==")
    jobs = [Job(0, (5, 1, 5))] * 3
    print(f"n=3 profile (5,1,5) B=10 nonpreempt min makespan="
          f"{nonpreempt_oracle_makespan(jobs, 10)} preempt min makespan="
          f"{preempt_oracle_makespan(jobs, 10)}")
    for b in (1, 2, 3, 4):
        combo = [tuple(b + 4 if k == i % 3 else b for k in range(3)) for i in range(4)]
        jj = [Job(0, p) for p in combo]
        for budget in (4 * b + 4, 4 * b + 8):
            print(f"base={b} B={budget} unscheduled_peak={peak(jj, unscheduled(jj))} "
                  f"proactive_delay={total_delay(jj, proactive(jj, budget))} "
                  f"static_delay={total_delay(jj, static(jj, budget))}")


if __name__ == "__main__":
    table1(); table2(); table3(); table4(); table5()
    table6(); table7(); table8(); table9()
