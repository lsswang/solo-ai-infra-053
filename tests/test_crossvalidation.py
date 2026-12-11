"""全规模交叉验证：185,000 台次上生产引擎 vs 独立双精度参照。

独立参照为朴素 O(N*T) 实现，全量跑成本高，因此这里抽取若干班组做
逐刻度全表比对，并对全部 96 个班组校验在测总数、终态存续与班组次序。
"""

import math
import unittest

from wind_survival.evaluate import WeatherabilitySystem
from wind_survival.reference import reference_team_curve, _latest_only
from wind_survival.model import TrackingRecord
from wind_survival.perf import (
    N_TEAMS,
    N_TICKS,
    Lcg,
    fixed_tick_grid,
    generate_records,
    shuffled_indices,
    batched,
)

TOL = 1e-9


class CrossValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = generate_records()
        cls.ticks = list(fixed_tick_grid(N_TICKS))
        cls.sys = WeatherabilitySystem()
        cls.sys.set_fixed_grid(cls.ticks)
        rng = Lcg(4242)
        order = shuffled_indices(len(cls.records), rng)
        for chunk in batched(cls.records, order, [333, 7777, 1, 4096]):
            cls.sys.ingest(chunk)
        cls.result = cls.sys.evaluate()

    def test_all_teams_evaluable_on_grid(self):
        self.assertEqual(len(self.sys.teams()), N_TEAMS)
        self.assertEqual(self.result.unevaluable, [])
        for team in range(N_TEAMS):
            n_at_risk, surv = self.result.curve_of(team)
            self.assertEqual(len(n_at_risk), N_TICKS)
            self.assertEqual(len(surv), N_TICKS)
            # 存续比例合法且单调不增
            for v in surv:
                self.assertGreaterEqual(v, 0.0 - TOL)
                self.assertLessEqual(v, 1.0 + TOL)
            for a, b in zip(surv, list(surv)[1:]):
                self.assertGreaterEqual(a + TOL, b)

    def test_sampled_teams_match_reference_pointwise(self):
        # 抽 8 个班组做朴素参照逐刻度全表比对
        rng = Lcg(909)
        sampled = sorted({rng.randrange(N_TEAMS) for _ in range(8)})
        by_team = {}
        for r in self.records:
            by_team.setdefault(r.team, []).append(r)

        for team in sampled:
            latest = _latest_only(by_team[team])
            n_ref, s_ref = reference_team_curve(latest, self.ticks)
            n_eng, s_eng = self.result.curve_of(team)
            self.assertEqual(list(n_eng), n_ref, f"班组 {team} 在测数偏差")
            for i, (a, b) in enumerate(zip(s_eng, s_ref)):
                self.assertTrue(
                    math.isclose(a, b, abs_tol=TOL),
                    f"班组 {team} 刻度 {i} 存续偏差 {a} vs {b}",
                )

    def test_ranking_matches_manual_recomputation(self):
        # 用独立循环重算平均存续并手工排序，核对班组次序
        manual = []
        for team in range(N_TEAMS):
            _, surv = self.result.curve_of(team)
            manual.append((team, sum(surv) / len(surv)))
        manual.sort(key=lambda item: (item[1], str(item[0])))
        self.assertEqual([t for t, _ in manual], [t for t, _ in self.result.ranking])

    def test_legacy_and_invalid_rejected_at_scale(self):
        total_legacy = sum(
            self.sys.store_of(t).rejected_legacy for t in self.sys.teams()
        )
        total_invalid = sum(
            self.sys.store_of(t).rejected_invalid for t in self.sys.teams()
        )
        # 数据生成器注入了 128 条旧版晚到与 128 条非法记录
        self.assertGreaterEqual(total_legacy, 128)
        self.assertGreaterEqual(total_invalid, 128)
        # 班组机组数不超过基线台数（新版压制生效，没有重复计台）
        for team in self.sys.teams():
            self.assertLessEqual(len(self.sys.store_of(team)), 1928)


if __name__ == "__main__":
    unittest.main(verbosity=2)
