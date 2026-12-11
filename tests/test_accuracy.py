"""硬指标一：边界场景与独立双精度参照逐点对齐（绝对偏差 <= 1e-9）。

覆盖边界：同刻既损又撤、整班无损、整班早撤、晚到改判、长尾归零段、
零时刻事件、全程在运与不可评估班组。
"""

import math
import unittest

from wind_survival.model import FAILED, RUNNING, WITHDRAWN, TrackingRecord
from wind_survival.engine import team_curve
from wind_survival.reference import reference_team_curve
from wind_survival.evaluate import WeatherabilitySystem

TOL = 1e-9


def rec(unit, rev, duration, outcome, team="T"):
    return TrackingRecord(team, unit, rev, duration, outcome)


def build_curve(records, ticks):
    sys_ = WeatherabilitySystem()
    sys_.set_fixed_grid(ticks)
    sys_.ingest(records)
    result = sys_.evaluate()
    n_at_risk, surv = result.curve_of("T")
    return list(n_at_risk), list(surv)


class HandCalculatedCases(unittest.TestCase):
    """手算可核验的小样本，先验证引擎本身的数学正确性。"""

    def _curve(self, records, ticks):
        return build_curve(records, ticks)

    def test_same_time_failure_and_withdrawal(self):
        # 4 台：t=10 时 1 损 1 撤；另两台分别 t=20 撤、t=30 损
        records = [
            rec("u1", 1, 10.0, FAILED),
            rec("u2", 1, 10.0, WITHDRAWN),
            rec("u3", 1, 20.0, WITHDRAWN),
            rec("u4", 1, 30.0, FAILED),
        ]
        ticks = [0.0, 10.0, 20.0, 30.0, 40.0]
        n, s = self._curve(records, ticks)
        # t=20 结算后剩 u4 一台；t=30 在测为 1（损坏结算前仍在风险集）
        self.assertEqual(n, [4, 4, 2, 1, 0])
        self.assertTrue(math.isclose(s[0], 1.0, abs_tol=TOL))
        # t=10：4 台中 1 台损坏 -> 3/4；撤离不进乘子
        self.assertTrue(math.isclose(s[1], 0.75, abs_tol=TOL))
        self.assertTrue(math.isclose(s[2], 0.75, abs_tol=TOL))
        # t=30：风险集仅剩 1 台且损坏 -> 0.75 * 0/1 = 0
        self.assertTrue(math.isclose(s[3], 0.0, abs_tol=TOL))
        # 长尾归零段：在测 0，存续冻结在 0，不再乘因子
        self.assertTrue(math.isclose(s[4], 0.0, abs_tol=TOL))

    def test_team_without_any_failure(self):
        # 整班无损：KM 全程为 1，只有在测数随撤离下降
        records = [
            rec("u1", 1, 5.0, WITHDRAWN),
            rec("u2", 1, 15.0, RUNNING),
            rec("u3", 1, 15.0, WITHDRAWN),
        ]
        ticks = [0.0, 5.0, 10.0, 15.0, 20.0]
        n, s = self._curve(records, ticks)
        # t=5：3 台在测（u1 结算前）；t=10：u2/u3（2 台）；
        # t=15：u2/u3 结算前仍在测（2 台）；t=20：全部退出
        self.assertEqual(n, [3, 3, 2, 2, 0])
        for v in s:
            self.assertTrue(math.isclose(v, 1.0, abs_tol=TOL))

    def test_all_withdrawn_early(self):
        # 整班早撤：全部右删失，S 恒为 1，基数迅速归零
        records = [
            rec("u1", 1, 2.0, WITHDRAWN),
            rec("u2", 1, 4.0, WITHDRAWN),
        ]
        ticks = [0.0, 2.0, 4.0, 8.0]
        n, s = self._curve(records, ticks)
        # t=2：u1 结算前仍在测（2 台），结算后退出；t=4：仅 u2（1 台）
        self.assertEqual(n, [2, 2, 1, 0])
        self.assertTrue(all(math.isclose(v, 1.0, abs_tol=TOL) for v in s))

    def test_zero_time_events(self):
        # 零时刻同时损坏与撤离
        records = [
            rec("u1", 1, 0.0, FAILED),
            rec("u2", 1, 0.0, WITHDRAWN),
            rec("u3", 1, 10.0, RUNNING),
        ]
        ticks = [0.0, 10.0]
        n, s = self._curve(records, ticks)
        self.assertEqual(n, [3, 1])
        self.assertTrue(math.isclose(s[0], 2.0 / 3.0, abs_tol=TOL))
        self.assertTrue(math.isclose(s[1], 2.0 / 3.0, abs_tol=TOL))

    def test_long_tail_zero_segment_freezes(self):
        records = [rec("u1", 1, 1.0, FAILED)]
        ticks = [0.0, 1.0, 2.0, 3.0, 4.0]
        n, s = self._curve(records, ticks)
        self.assertEqual(n, [1, 1, 0, 0, 0])
        self.assertTrue(math.isclose(s[1], 0.0, abs_tol=TOL))
        # 风险集耗尽后冻结在 0，不产生 0/0
        for v in s[2:]:
            self.assertEqual(v, 0.0)

    def test_running_units_occupy_risk_set_until_observation_end(self):
        # 在运机组在观察期内占基数，期末退出（右删失，不进乘子）
        records = [
            rec("u1", 1, 100.0, RUNNING),
            rec("u2", 1, 50.0, FAILED),
        ]
        ticks = [0.0, 50.0, 75.0, 100.0, 120.0]
        n, s = self._curve(records, ticks)
        self.assertEqual(n, [2, 2, 1, 1, 0])
        self.assertTrue(math.isclose(s[1], 0.5, abs_tol=TOL))
        self.assertTrue(math.isclose(s[3], 0.5, abs_tol=TOL))


class EngineMatchesReference(unittest.TestCase):
    """生产引擎与独立朴素参照在全部刻度逐点一致。"""

    def _assert_match(self, latest_records, ticks):
        n_ref, s_ref = reference_team_curve(latest_records, ticks)
        durations = [r.duration for r in latest_records]
        outcomes = [r.outcome for r in latest_records]
        from array import array

        curve = team_curve(array("d", durations), array("b", outcomes), ticks)
        self.assertIsNotNone(curve)
        n_eng, s_eng = curve
        self.assertEqual(list(n_eng), n_ref)
        for a, b in zip(s_eng, s_ref):
            self.assertTrue(math.isclose(a, b, abs_tol=TOL), f"{a} != {b}")

    def test_mixed_outcomes_dense_ticks(self):
        rng_seed = [7]
        def rnd():
            rng_seed[0] = (rng_seed[0] * 48271) % 2147483647
            return rng_seed[0] / 2147483647.0

        records = []
        for u in range(60):
            duration = round(rnd() * 100.0, 3)
            outcome = (u * 7 + 3) % 3
            records.append(rec(f"u{u}", 1, duration, outcome))
        ticks = sorted({round(rnd() * 110.0, 3) for _ in range(120)})
        self._assert_match(records, ticks)

    def test_collapsed_all_same_duration(self):
        records = [rec(f"u{u}", 1, 7.0, u % 3) for u in range(9)]
        ticks = [0.0, 7.0, 14.0]
        self._assert_match(records, ticks)

    def test_empty_team_is_none(self):
        from array import array

        self.assertIsNone(team_curve(array("d"), array("b"), [0.0, 1.0]))
        self.assertIsNone(reference_team_curve([], [0.0, 1.0]))


class LateRevisionAndUnevaluable(unittest.TestCase):
    def test_legacy_revision_cannot_erase_newer(self):
        sys_ = WeatherabilitySystem()
        sys_.ingest([rec("u1", 1, 10.0, FAILED)])
        # 新版改判为完好撤离
        sys_.ingest([rec("u1", 2, 10.0, WITHDRAWN)])
        outcome = sys_.store_of("T").units_snapshot()[0]
        self.assertEqual(outcome[3], WITHDRAWN)
        self.assertEqual(outcome[1], 2)
        # 旧版晚到：拒绝，新版不被抹除
        report = sys_.apply_revision(rec("u1", 1, 10.0, FAILED))
        self.assertFalse(report["accepted"])
        self.assertIn("旧版晚到", report["reason"])
        outcome = sys_.store_of("T").units_snapshot()[0]
        self.assertEqual(outcome[3], WITHDRAWN)
        self.assertEqual(outcome[1], 2)
        self.assertEqual(sys_.store_of("T").rejected_legacy, 1)

    def test_late_revision_reverses_curve(self):
        sys_ = WeatherabilitySystem()
        sys_.set_fixed_grid([0.0, 10.0, 20.0])
        sys_.ingest([
            rec("u1", 1, 10.0, WITHDRAWN),
            rec("u2", 1, 10.0, WITHDRAWN),
        ])
        before = sys_.evaluate()
        _, s_before = before.curve_of("T")
        self.assertTrue(all(v == 1.0 for v in s_before))
        # 晚到新版：两台都改判真实损坏
        sys_.apply_revision(rec("u1", 2, 10.0, FAILED))
        sys_.apply_revision(rec("u2", 2, 10.0, FAILED))
        _, s_after = sys_._curves["T"]
        self.assertTrue(math.isclose(s_after[1], 0.0, abs_tol=TOL))

    def test_unevaluable_team_marked_not_borrowed(self):
        sys_ = WeatherabilitySystem()
        sys_.ingest([rec("u1", 1, 10.0, FAILED, team="A")])
        sys_.ingest([
            TrackingRecord("B", "x", 1, -5.0, FAILED),
            TrackingRecord("B", "y", 1, 3.0, 77),
        ])
        result = sys_.evaluate()
        self.assertTrue(result.is_evaluable("A"))
        self.assertFalse(result.is_evaluable("B"))
        self.assertEqual(result.unevaluable, ["B"])
        self.assertIsNone(result.curve_of("B"))
        # 快照同样拒绝借邻班充数
        self.assertIsNone(sys_.survival_snapshot("B", 0.0, 10.0))

    def test_invalid_records_rejected(self):
        sys_ = WeatherabilitySystem()
        sys_.ingest([
            TrackingRecord("T", "u1", 0, 1.0, FAILED),
            TrackingRecord("T", "u2", 1, -1.0, FAILED),
            TrackingRecord("T", "u3", 1, 1.0, 42),
        ])
        self.assertFalse(sys_.store_of("T").is_evaluable())
        self.assertEqual(sys_.store_of("T").rejected_invalid, 3)

    def test_three_outcomes_at_same_instant(self):
        # 同刻 1 损、1 撤、1 在运：仅损坏进乘子，在测数结算前为 3
        records = [
            rec("u1", 1, 10.0, FAILED),
            rec("u2", 1, 10.0, WITHDRAWN),
            rec("u3", 1, 10.0, RUNNING),
        ]
        n, s = build_curve(records, [0.0, 10.0, 20.0])
        self.assertEqual(n, [3, 3, 0])
        self.assertTrue(math.isclose(s[1], 2.0 / 3.0, abs_tol=TOL))
        self.assertTrue(math.isclose(s[2], 2.0 / 3.0, abs_tol=TOL))

    def test_late_revision_failure_to_withdrawal_and_back(self):
        # 晚到改判双向：损坏 -> 撤离（S 回升），再 -> 损坏（S 回落）
        sys_ = WeatherabilitySystem()
        sys_.set_fixed_grid([0.0, 10.0, 20.0])
        sys_.ingest([
            rec("u1", 1, 10.0, FAILED),
            rec("u2", 1, 20.0, RUNNING),
        ])
        sys_.evaluate()
        _, s0 = sys_._curves["T"]
        self.assertTrue(math.isclose(s0[1], 0.5, abs_tol=TOL))

        r1 = sys_.apply_revision(rec("u1", 2, 10.0, WITHDRAWN))
        self.assertTrue(r1["accepted"])
        _, s1 = sys_._curves["T"]
        self.assertTrue(all(math.isclose(v, 1.0, abs_tol=TOL) for v in s1))

        r2 = sys_.apply_revision(rec("u1", 3, 10.0, FAILED))
        self.assertTrue(r2["accepted"])
        _, s2 = sys_._curves["T"]
        for a, b in zip(s2, s0):
            self.assertTrue(math.isclose(a, b, abs_tol=TOL))
        # 更早的 rev2 此时成为旧版晚到，拒收
        r3 = sys_.apply_revision(rec("u1", 2, 10.0, WITHDRAWN))
        self.assertFalse(r3["accepted"])
        _, s3 = sys_._curves["T"]
        for a, b in zip(s3, s0):
            self.assertTrue(math.isclose(a, b, abs_tol=TOL))


if __name__ == "__main__":
    unittest.main(verbosity=2)
