"""硬指标一（不变性部分）。

同一数据在以下扰动下，各考察时刻的在测数与存续估值（相比独立双精度
参照绝对偏差 <= 1e-9）以及班组次序都不得走样：

1. 到达顺序打散（Fisher–Yates）；
2. 改变工作分批（多种批大小拼接）；
3. 全部时长统一乘以正比例因子再还原（小时 -> 天 -> 小时等）；
4. 单机晚到订正后，结果仍与参照逐点一致。
"""

import math
import unittest

from wind_survival.model import FAILED, RUNNING, WITHDRAWN, TrackingRecord
from wind_survival.evaluate import WeatherabilitySystem
from wind_survival.reference import reference_evaluate, _latest_only
from wind_survival.perf import Lcg, shuffled_indices, batched

TOL = 1e-9


def build_dataset(seed=11):
    rng = Lcg(seed)
    records = []
    for team in range(5):
        for unit in range(40):
            duration = float(rng.randrange(50)) + rng.random()
            outcome = (team + unit) % 3
            records.append(TrackingRecord(team, f"u{unit}", 1, duration, outcome))
    # 追加晚到新版（每台机组至多一条 rev2）与少量旧版晚到（rev1 不覆盖自身）
    rev2_units = set()
    while len(rev2_units) < 30:
        team = rng.randrange(5)
        unit = rng.randrange(40)
        if (team, unit) in rev2_units:
            continue
        rev2_units.add((team, unit))
        records.append(TrackingRecord(team, f"u{unit}", 2, float(rng.randrange(60)), rng.randrange(3)))
    for _ in range(10):
        team = rng.randrange(5)
        unit = rng.randrange(40)
        # 仅给已有 rev2 的机组发 rev1，才是确定的“旧版晚到”
        if (team, unit) in rev2_units:
            records.append(TrackingRecord(team, f"u{unit}", 1, 42.0, FAILED))
    return records


def assert_against_reference(testcase: unittest.TestCase, system: WeatherabilitySystem, records, ticks):
    result = system.evaluate()
    ref = reference_evaluate(records, ticks)
    testcase.assertEqual(sorted(result.curves.keys()), sorted(ref.keys()))
    for team, ref_curve in ref.items():
        eng_curve = result.curves[team]
        if ref_curve is None:
            testcase.assertIsNone(eng_curve)
            continue
        n_ref, s_ref = ref_curve
        n_eng, s_eng = eng_curve
        testcase.assertEqual(list(n_eng), n_ref, f"班组 {team} 在测数不一致")
        for i, (a, b) in enumerate(zip(s_eng, s_ref)):
            testcase.assertTrue(math.isclose(a, b, abs_tol=TOL), f"班组 {team} 刻度 {i}: {a} != {b}")
    return result


class InvarianceSuite(unittest.TestCase):
    def setUp(self):
        self.records = build_dataset()
        self.ticks = sorted({r.duration for r in self.records})

    def _run(self, order=None, batch_sizes=None):
        sys_ = WeatherabilitySystem()
        sys_.set_fixed_grid(self.ticks)
        if order is None:
            order = list(range(len(self.records)))
        if batch_sizes is None:
            batch_sizes = [len(self.records)]
        for chunk in batched(self.records, order, batch_sizes):
            sys_.ingest(chunk)
        return assert_against_reference(self, sys_, self.records, self.ticks)

    def test_baseline_matches_reference(self):
        self._run()

    def test_shuffled_arrival_order(self):
        rng = Lcg(99)
        order = shuffled_indices(len(self.records), rng)
        result_a = self._run(order=order, batch_sizes=[7])
        # 再换一个种子打散，结果仍一致
        order2 = shuffled_indices(len(self.records), Lcg(7))
        result_b = self._run(order=order2, batch_sizes=[1000])
        self.assertEqual(
            [(t, round(v, 12)) for t, v in result_a.ranking],
            [(t, round(v, 12)) for t, v in result_b.ranking],
        )

    def test_batch_size_variations(self):
        base = self._run(batch_sizes=[len(self.records)])
        for sizes in ([1], [3], [17], [128, 64, 256, 1, 9], [50000]):
            rng = Lcg(3)
            order = shuffled_indices(len(self.records), rng)
            result = self._run(order=order, batch_sizes=sizes)
            self.assertEqual(
                [(t, round(v, 12)) for t, v in base.ranking],
                [(t, round(v, 12)) for t, v in result.ranking],
            )

    def test_duration_scale_round_trip(self):
        # 小时 -> 天（/24）-> 小时（*24）：先整体换算再还原，曲线不得走样
        factor_out, factor_back = 1.0 / 24.0, 24.0
        scaled = [r.scaled(factor_out) for r in self.records]
        restored = [r.scaled(factor_back) for r in scaled]
        for orig, back in zip(self.records, restored):
            self.assertTrue(math.isclose(orig.duration, back.duration, abs_tol=TOL))

        ticks_scaled = [t * factor_out for t in self.ticks]
        sys_scaled = WeatherabilitySystem()
        sys_scaled.set_fixed_grid(ticks_scaled)
        sys_scaled.ingest(scaled)
        result_scaled = sys_scaled.evaluate()

        # 还原后的系统在“自身刻度”上与独立参照逐点对齐
        ticks_back = sorted({r.duration for r in restored})
        sys_back = WeatherabilitySystem()
        sys_back.set_fixed_grid(ticks_back)
        sys_back.ingest(restored)
        result_back = sys_back.evaluate()
        ref_back = reference_evaluate(restored, ticks_back)

        for team in ref_back:
            n_eng, s_eng = result_back.curves[team]
            n_ref, s_ref = ref_back[team]
            self.assertEqual(list(n_eng), n_ref)
            for a, b in zip(s_eng, s_ref):
                self.assertTrue(math.isclose(a, b, abs_tol=TOL))
            # 缩放态与还原态的存续比例逐点相同（尺度不变）
            _, s_scaled = result_scaled.curves[team]
            _, s_back = result_back.curves[team]
            for a, b in zip(s_scaled, s_back):
                self.assertTrue(math.isclose(a, b, abs_tol=TOL))
            # 刻度网格满足严格的正反换算关系
            for t_s, t_b in zip(result_scaled.ticks, result_back.ticks):
                self.assertTrue(math.isclose(t_s * factor_back, t_b, abs_tol=TOL))

        # 班组次序在换算前后完全一致
        self.assertEqual(
            [t for t, _ in result_scaled.ranking],
            [t for t, _ in result_back.ranking],
        )

    def test_arbitrary_positive_scale_preserves_survival(self):
        # 任意正比例因子（非整数比）：S(t/k) 的形状不变
        k = 3.7
        scaled = [r.scaled(k) for r in self.records]
        sys_a = WeatherabilitySystem()
        sys_a.ingest(self.records)
        sys_b = WeatherabilitySystem()
        sys_b.ingest(scaled)
        ra = sys_a.evaluate()
        rb = sys_b.evaluate()
        self.assertEqual(ra.ranking, rb.ranking)
        for team in ra.curves:
            _, sa = ra.curves[team]
            _, sb = rb.curves[team]
            for a, b in zip(sa, sb):
                self.assertTrue(math.isclose(a, b, abs_tol=TOL))

    def test_ranking_deterministic_under_permutation(self):
        r1 = self._run(batch_sizes=[13]).ranking
        r2 = self._run(order=shuffled_indices(len(self.records), Lcg(123)),
                       batch_sizes=[2, 5, 11]).ranking
        self.assertEqual(r1, r2)

    def test_late_single_unit_correction_still_matches_reference(self):
        correction = TrackingRecord(2, "u7", 9, 33.25, FAILED)
        merged = self.records + [correction]
        merged_ticks = sorted({r.duration for r in merged})
        sys_ = WeatherabilitySystem()
        sys_.set_fixed_grid(merged_ticks)
        sys_.ingest(self.records)
        sys_.apply_revision(correction)
        assert_against_reference(self, sys_, merged, merged_ticks)


if __name__ == "__main__":
    unittest.main(verbosity=2)
