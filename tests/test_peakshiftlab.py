import os
import sys
import unittest
from fractions import Fraction
from itertools import product

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from peakshiftlab.core import (  # noqa: E402
    Job, best_order_delay, census, load_profile, makespan,
    nonpreempt_oracle_makespan, oracle_min_delay, oracle_pareto, peak,
    policy_row, predict_magnitude, predict_timing_shift,
    preempt_oracle_makespan, proactive, reactive, static, summarize,
    total_delay, unscheduled, worst_order_delay,
)

JOBS_LIST = list(census())


def means(budget, fn):
    return summarize([policy_row(j, fn(j), budget) for j in JOBS_LIST])


class TestBasics(unittest.TestCase):
    def test_peak_delay_makespan(self):
        jobs = [Job(0, (5, 1, 1)), Job(1, (1, 5, 1))]
        self.assertEqual(peak(jobs, [0, 1]), 6)
        self.assertEqual(total_delay(jobs, [2, 1]), 2)
        self.assertEqual(makespan(jobs, [0, 1]), 4)

    def test_invalid_job(self):
        with self.assertRaises(ValueError):
            Job(-1, (1,))
        with self.assertRaises(ValueError):
            Job(0, ())
        with self.assertRaises(ValueError):
            Job(0, (1, 0))

    def test_unscheduled(self):
        jobs = [Job(2, (3, 3)), Job(0, (1,))]
        self.assertEqual(unscheduled(jobs), [2, 0])

    def test_oracle_matches_brute_force(self):
        jobs = [Job(0, (5, 1, 1)), Job(0, (1, 5, 1)), Job(0, (1, 1, 5))]
        for budget in (6, 8, 10):
            brute = min(total_delay(jobs, s) for s in product(range(9), repeat=3)
                        if peak(jobs, s) <= budget)
            self.assertEqual(oracle_min_delay(jobs, budget)[0], brute)

    def test_oracle_infeasible_single_job_over_budget(self):
        self.assertIsNone(oracle_min_delay([Job(0, (9, 1))], 8))

    def test_pareto_frontier_monotone(self):
        jobs = [Job(0, (5, 1, 1)), Job(0, (5, 1, 1))]
        fr = oracle_pareto(jobs, max_start=4)
        self.assertEqual(fr[0][1], max(d for _, d in fr))
        self.assertTrue(all(fr[i][1] > fr[i + 1][1] for i in range(len(fr) - 1)))


class TestCensus(unittest.TestCase):
    def test_census_size_and_unscheduled_peak(self):
        self.assertEqual(len(JOBS_LIST), 1296)
        s = means(8, unscheduled)
        self.assertEqual(s["peak"], Fraction(203, 18))
        self.assertEqual(s["oom"], Fraction(7, 8))

    def test_reactive_ooms_proactive_never(self):
        for budget in (6, 8, 10, 12):
            self.assertGreater(means(budget, lambda j: reactive(j, budget))["oom"], 0)
            self.assertEqual(means(budget, lambda j: proactive(j, budget))["oom"], 0)
            self.assertEqual(means(budget, lambda j: static(j, budget))["oom"], 0)

    def test_reactive_b8_exact(self):
        s = means(8, lambda j: reactive(j, 8))
        self.assertEqual(s["oom"], Fraction(433, 648))
        self.assertEqual(s["delay"], Fraction(439, 648))

    def test_proactive_b8_exact_and_static_delay_multiple(self):
        pro = means(8, lambda j: proactive(j, 8))
        sta = means(8, lambda j: static(j, 8))
        self.assertEqual(pro["peak"], Fraction(1679, 216))
        self.assertEqual(pro["delay"], Fraction(241, 108))
        self.assertEqual(sta["delay"], Fraction(123, 16))
        self.assertGreater(sta["delay"], 3 * pro["delay"])

    def test_proactive_peak_reduction_vs_unscheduled_b8(self):
        pro = means(8, lambda j: proactive(j, 8))
        un = means(8, unscheduled)
        reduction = 1 - pro["peak"] / un["peak"]
        self.assertEqual(reduction, Fraction(757, 2436))
        self.assertGreater(reduction, Fraction(3, 10))

    def test_oracle_gap(self):
        for budget, oracle_mean, optimal in [(6, Fraction(139, 36), 535),
                                             (8, Fraction(1075, 648), 934)]:
            tot_oracle = 0
            opt = 0
            for jobs in JOBS_LIST:
                od, _ = oracle_min_delay(jobs, budget)
                tot_oracle += od
                opt += int(total_delay(jobs, proactive(jobs, budget)) == od)
            self.assertEqual(Fraction(tot_oracle, len(JOBS_LIST)), oracle_mean)
            self.assertEqual(opt, optimal)

    def test_order_is_almost_the_whole_gap(self):
        # Best admission order equals the oracle mean at B=8 and is within
        # 11/1296 of it at B=6; worst order is far worse than arrival order.
        for budget, best_mean in [(6, Fraction(5015, 1296)),
                                  (8, Fraction(1075, 648))]:
            tot_best = sum(best_order_delay(j, budget) for j in JOBS_LIST)
            self.assertEqual(Fraction(tot_best, len(JOBS_LIST)), best_mean)
        tot_worst = sum(worst_order_delay(j, 8) for j in JOBS_LIST)
        self.assertEqual(Fraction(tot_worst, len(JOBS_LIST)), Fraction(565, 162))

    def test_burst_position_order_beats_arrival(self):
        def pos_order(jobs):
            return sorted(range(4), key=lambda i: (
                max(range(3), key=lambda k: jobs[i].profile[k]), i))
        tot = sum(total_delay(j, proactive(j, 8, order=pos_order(j)))
                  for j in JOBS_LIST)
        self.assertEqual(Fraction(tot, len(JOBS_LIST)), Fraction(1267, 648))


class TestPredictionError(unittest.TestCase):
    def test_underprediction_is_catastrophic(self):
        for err, oom in [(-2, Fraction(7, 8)), (-1, Fraction(247, 324))]:
            rows = []
            for jobs in JOBS_LIST:
                pred = [predict_magnitude(j.profile, err) for j in jobs]
                rows.append(policy_row(jobs, proactive(jobs, 8, predicted=pred), 8))
            self.assertEqual(summarize(rows)["oom"], oom)

    def test_overprediction_only_costs_delay(self):
        rows = []
        for jobs in JOBS_LIST:
            pred = [predict_magnitude(j.profile, 2) for j in jobs]
            rows.append(policy_row(jobs, proactive(jobs, 8, predicted=pred), 8))
        s = summarize(rows)
        self.assertEqual(s["oom"], 0)
        self.assertEqual(s["delay"], Fraction(3457, 648))

    def test_timing_shift_same_delay_but_ooms(self):
        for shift, oom in [(-1, Fraction(443, 1296)), (1, Fraction(41, 108))]:
            rows = []
            for jobs in JOBS_LIST:
                pred = [predict_timing_shift(j.profile, shift) for j in jobs]
                rows.append(policy_row(jobs, proactive(jobs, 8, predicted=pred), 8))
            s = summarize(rows)
            self.assertEqual(s["oom"], oom)
            self.assertEqual(s["delay"], Fraction(241, 108))

    def test_margin_one_eliminates_oom_in_iid_error_case(self):
        combo = [tuple(5 if k == i % 3 else 1 for k in range(3)) for i in range(4)]
        jobs = [Job(0, p) for p in combo]
        for margin, oom in [(0, Fraction(7, 64)), (1, Fraction(0))]:
            rows = []
            for errs in product((-2, -1, 0, 1), repeat=4):
                pred = [predict_magnitude(p, e, margin) for p, e in zip(combo, errs)]
                rows.append(policy_row(jobs, proactive(jobs, 8, predicted=pred), 8))
            self.assertEqual(summarize(rows)["oom"], oom)


class TestStructure(unittest.TestCase):
    def test_late_burst_erases_elastic_advantage(self):
        delays = []
        for pos in range(3):
            jobs = [Job(0, tuple(5 if k == pos else 1 for k in range(3)))] * 6
            delays.append(total_delay(jobs, proactive(jobs, 10)))
            self.assertEqual(total_delay(jobs, static(jobs, 10)), 18)
        self.assertEqual(delays, [10, 12, 18])

    def test_feedback_fixes_common_error(self):
        base = [tuple(5 if k == i % 3 else 1 for k in range(3)) for i in range(6)]
        jobs = [Job(0, base[0]), Job(0, base[1])] + [Job(3, p) for p in base[2:]]
        for err in (-2, -1, 0, 1, 2):
            pred = [predict_magnitude(p, err) for p in base]
            st1 = proactive(jobs[:2], 8, predicted=pred[:2])
            fb = proactive(jobs, 8, predicted=base,
                           init_load=load_profile(jobs[:2], st1),
                           init_starts=st1 + [None] * 4)
            self.assertEqual((peak(jobs, fb), total_delay(jobs, fb)), (8, 1))
        pred = [predict_magnitude(p, -2) for p in base]
        self.assertEqual(peak(jobs, proactive(jobs, 8, predicted=pred)), 12)

    def test_arrival_spread_one_slot_removes_peak(self):
        jobs0 = [Job(0, (5, 1, 1))] * 6
        jobs1 = [Job(i, (5, 1, 1)) for i in range(6)]
        self.assertEqual(peak(jobs0, unscheduled(jobs0)), 30)
        self.assertEqual(peak(jobs1, unscheduled(jobs1)), 7)
        self.assertEqual(total_delay(jobs1, proactive(jobs1, 10)), 0)

    def test_preemption_oracle(self):
        jobs = [Job(0, (5, 1, 5))] * 3
        self.assertEqual(nonpreempt_oracle_makespan(jobs, 10), 6)
        self.assertEqual(preempt_oracle_makespan(jobs, 10), 4)

    def test_capacity_delay_per_job_grows(self):
        delays = []
        for n in (4, 8, 14):
            combo = [tuple(5 if k == i % 3 else 1 for k in range(3))
                     for i in range(n)]
            jobs = [Job(0, p) for p in combo]
            st = proactive(jobs, 10)
            self.assertLessEqual(peak(jobs, st), 10)
            delays.append(Fraction(total_delay(jobs, st), n))
        self.assertEqual(delays, [Fraction(3, 4), Fraction(17, 8), Fraction(9, 2)])


if __name__ == "__main__":
    unittest.main()
