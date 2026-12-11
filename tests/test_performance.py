"""硬指标三：规模压测（默认运行；设置 SKIP_PERF=1 可跳过）。

口径
----
* 185,000 台次记录、96 个风场班组、固定 1,920 个时间刻度；
* 先做一次不计时暖机（独立进程内独立系统实例），再正式计量；
* 正式轮：全量评估 + 调拨三回，整体 <= 6 秒；
* 其后 20 次单机晚到修订，每次刷新（接收 + 班组曲线重算 + 调拨状态
  联动）<= 40 毫秒；
* 工作进程常驻内存增幅 <= 62 MiB（以空基线系统的 RSS 为起点计量）。
"""

import os
import unittest

from wind_survival.evaluate import WeatherabilitySystem
from wind_survival.allocation import SparesDesk, AllocationRequest, RESERVED, QUEUED_SHORT
from wind_survival.perf import (
    N_RECORDS,
    N_TEAMS,
    N_TICKS,
    Lcg,
    Timer,
    fixed_tick_grid,
    generate_records,
    shuffled_indices,
    batched,
    pick_late_revision,
    rss_mib,
)

TIME_BUDGET_S = 6.0
REFRESH_BUDGET_MS = 40.0
MEMORY_BUDGET_MIB = 62.0


def _build_system(records, ticks, rng_seed, batch_sizes):
    sys_ = WeatherabilitySystem()
    sys_.set_fixed_grid(ticks)
    rng = Lcg(rng_seed)
    order = shuffled_indices(len(records), rng)
    for chunk in batched(records, order, batch_sizes):
        sys_.ingest(chunk)
    desk = SparesDesk(sys_.survival_snapshot)
    for wh in ("W1", "W2", "W3", "W4"):
        desk.set_stock(wh, 2_000)
    for farm in range(N_TEAMS):
        desk.open_window(farm)
    sys_.attach_spares(desk)
    return sys_, desk


def _three_allocation_rounds(desk, ticks, rng):
    requests = []
    for round_id in range(3):
        for team in range(N_TEAMS):
            wh = ("W1", "W2", "W3", "W4")[team % 4]
            start = ticks[rng.randrange(N_TICKS // 2)]
            end = ticks[N_TICKS - 1 - rng.randrange(N_TICKS // 4)]
            if end < start:
                start, end = end, start
            req = AllocationRequest(
                f"R{round_id}-{team}",
                team,
                wh,
                team,
                start,
                end,
                1 + rng.randrange(4),
                0.98,  # 高阈值：绝大多数班组都会跌破，确保大量预留单可被晚到改判联动
            )
            requests.append(req)
            desk.decide(req)
    return requests


@unittest.skipIf(os.environ.get("SKIP_PERF") == "1", "环境变量 SKIP_PERF=1 跳过压测")
class PerformanceSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = generate_records()
        cls.ticks = list(fixed_tick_grid(N_TICKS))
        # 暖机：独立实例，先把热路径走一遍（不计入正式计时与内存增幅）
        warm, _ = _build_system(cls.records, cls.ticks, 1, [4096])
        warm.evaluate()

    def test_scale_timing_memory_and_refresh(self):
        baseline_rss = rss_mib()

        # ---- 正式计时轮：摄入（打散+分批）+ 全量评估 + 调拨三回 ----
        with Timer() as total_timer:
            sys_, desk = _build_system(self.records, self.ticks, 2, [1024, 4096, 8192, 1])
            with Timer() as eval_timer:
                result = sys_.evaluate()
            rng = Lcg(2027)
            with Timer() as alloc_timer:
                requests = _three_allocation_rounds(desk, self.ticks, rng)

        peak_rss = rss_mib()
        rss_growth = peak_rss - baseline_rss

        # ---- 20 次单机晚到修订刷新 ----
        refresh_rng = Lcg(77)
        refresh_times_ms = []
        flip_seen = False
        for k in range(20):
            rev = pick_late_revision(refresh_rng)
            with Timer() as t:
                report = sys_.apply_revision(rev)
            self.assertTrue(report["accepted"])
            refresh_times_ms.append(t.elapsed * 1000.0)
            if report["touched_orders"]:
                flip_seen = True

        # ---- 断言 ----
        self.assertEqual(len(result.ticks), N_TICKS)
        self.assertEqual(len(sys_.teams()), N_TEAMS)
        # 全部班组均有有效机组（压测数据保证）
        self.assertEqual(result.unevaluable, [])
        self.assertTrue(flip_seen, "20 次晚到修订中应至少有一次联动到未决调拨单")

        total_s = total_timer.elapsed
        self.assertLessEqual(
            total_s,
            TIME_BUDGET_S,
            f"全量评估+调拨三回 {total_s:.3f}s 超过 {TIME_BUDGET_S}s "
            f"(评估 {eval_timer.elapsed:.3f}s, 调拨 {alloc_timer.elapsed:.3f}s)",
        )
        worst = max(refresh_times_ms)
        self.assertLessEqual(
            worst,
            REFRESH_BUDGET_MS,
            f"单机晚到刷新最慢 {worst:.2f}ms 超过 {REFRESH_BUDGET_MS}ms",
        )
        self.assertLessEqual(
            rss_growth,
            MEMORY_BUDGET_MIB,
            f"常驻内存增幅 {rss_growth:.2f} MiB 超过 {MEMORY_BUDGET_MIB} MiB "
            f"(基线 {baseline_rss:.2f}, 峰值 {peak_rss:.2f})",
        )

        # 打印实测数字（即便通过也留痕）
        print(
            "\n[压测] 记录=%d 班组=%d 刻度=%d\n"
            "  正式轮总计 %.3fs（评估 %.3fs / 调拨三回 %.3fs，预算 %.1fs）\n"
            "  20 次晚到刷新：平均 %.2fms / 最慢 %.2fms（预算 %.1fms）\n"
            "  常驻增幅 %.2f MiB（基线 %.2f -> 峰值 %.2f，预算 %.1f MiB）\n"
            "  调拨单：%d 张，其中预留/出库类终态 %d 张"
            % (
                N_RECORDS,
                N_TEAMS,
                N_TICKS,
                total_s,
                eval_timer.elapsed,
                alloc_timer.elapsed,
                TIME_BUDGET_S,
                sum(refresh_times_ms) / len(refresh_times_ms),
                worst,
                REFRESH_BUDGET_MS,
                rss_growth,
                baseline_rss,
                peak_rss,
                MEMORY_BUDGET_MIB,
                len(desk.archive()),
                sum(1 for a in desk.archive() if a["status"] == RESERVED),
            )
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
