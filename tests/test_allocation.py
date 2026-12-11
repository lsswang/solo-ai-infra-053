"""硬指标二：备件库存扣减、大修关窗阻拦、上下游单侧改值对比与
旧调拨单翻查。
"""

import unittest

from wind_survival.model import FAILED, RUNNING, WITHDRAWN, TrackingRecord
from wind_survival.evaluate import WeatherabilitySystem
from wind_survival.allocation import (
    SparesDesk,
    AllocationRequest,
    RESERVED,
    ISSUED,
    QUEUED_SHORT,
    QUEUED_CLOSED,
    REJECTED_HEALTHY,
    REJECTED_UNEVALUABLE,
)


def build_system():
    sys_ = WeatherabilitySystem()
    # 班组 A：两台 t=10 完好撤离，两台 t=20（一损一在运）
    sys_.ingest([
        TrackingRecord("A", "a1", 1, 10.0, WITHDRAWN),
        TrackingRecord("A", "a2", 1, 10.0, WITHDRAWN),
        TrackingRecord("A", "a3", 1, 20.0, FAILED),
        TrackingRecord("A", "a4", 1, 20.0, RUNNING),
        # 班组 B：整班完好，无损坏
        TrackingRecord("B", "b1", 1, 15.0, RUNNING),
        TrackingRecord("B", "b2", 1, 25.0, WITHDRAWN),
    ])
    # 班组 C 全无有效机组
    sys_.ingest([TrackingRecord("C", "c1", 1, -1.0, FAILED)])
    sys_.evaluate()

    desk = SparesDesk(sys_.survival_snapshot)
    desk.set_stock("W1", 10)
    desk.set_stock("W2", 2)
    desk.open_window("farmX")
    desk.open_window("farmY")
    sys_.attach_spares(desk)
    return sys_, desk


def req(request_id, team="A", warehouse="W1", farm="farmX",
        start=0.0, end=20.0, qty=2, threshold=0.9):
    return AllocationRequest(request_id, team, warehouse, farm, start, end, qty, threshold)


class AllocationBasics(unittest.TestCase):
    def setUp(self):
        self.sys_, self.desk = build_system()

    def test_healthy_team_rejected_without_touching_stock(self):
        # 班组 B 全程 S=1，高于阈值 0.9
        order = self.desk.decide(req("R-B", team="B"))
        self.assertEqual(order.status, REJECTED_HEALTHY)
        self.assertEqual(self.desk.stock_of("W1"), 10)
        self.assertEqual(order.warnings, [])

    def test_unevaluable_team_rejected_no_borrowing(self):
        order = self.desk.decide(req("R-C", team="C"))
        self.assertEqual(order.status, REJECTED_UNEVALUABLE)
        self.assertIn("不可评估", order.reason)
        self.assertEqual(self.desk.stock_of("W1"), 10)

    def test_stock_deducted_once_on_reserve_and_issue(self):
        order = self.desk.decide(req("R-1", qty=3))
        self.assertEqual(order.status, RESERVED)
        self.assertEqual(self.desk.stock_of("W1"), 7)
        self.assertTrue(order.warnings)  # 跌破阈值必触发预警
        # 条件不变时重复过闸：结论一致且库存不重扣
        again = self.desk.decide(req("R-1", qty=3))
        self.assertIs(again, order)
        self.assertEqual(self.desk.stock_of("W1"), 7)
        # 出库不二次扣减；出库后成为不可变终态
        issued = self.desk.issue("R-1")
        self.assertEqual(issued.status, ISSUED)
        self.assertEqual(self.desk.stock_of("W1"), 7)
        self.desk.decide(req("R-1", qty=3))
        self.assertEqual(self.desk.stock_of("W1"), 7)

    def test_shortage_queues_without_deduction(self):
        order = self.desk.decide(req("R-2", warehouse="W2", qty=5))
        self.assertEqual(order.status, QUEUED_SHORT)
        self.assertEqual(self.desk.stock_of("W2"), 2)  # 未扣
        # 补货后重判 -> 预留并扣减
        self.desk.set_stock("W2", 8)
        self.desk.refresh_all()
        self.assertEqual(order.status, RESERVED)
        self.assertEqual(self.desk.stock_of("W2"), 3)

    def test_closed_window_queues_and_reopens(self):
        self.desk.close_window("farmX")
        order = self.desk.decide(req("R-3", farm="farmX"))
        self.assertEqual(order.status, QUEUED_CLOSED)
        self.assertEqual(self.desk.stock_of("W1"), 10)
        # 另一开放风场的合规单照常领件，库存不重扣
        other = self.desk.decide(req("R-4", farm="farmY", qty=1))
        self.assertEqual(other.status, RESERVED)
        self.assertEqual(self.desk.stock_of("W1"), 9)
        # 开窗后重判，关窗队列单据恢复办理
        self.desk.open_window("farmX")
        self.desk.refresh_all()
        self.assertEqual(order.status, RESERVED)
        self.assertEqual(self.desk.stock_of("W1"), 7)  # 再扣 2，R-4 不重扣

    def test_snapshot_versioned_on_order(self):
        order = self.desk.decide(req("R-5"))
        self.assertIsNotNone(order.snapshot)
        self.assertLessEqual(order.snapshot["min_survival"], 0.9)
        self.assertEqual(order.snapshot["ticks"], 3)  # t=0,10,20
        self.assertEqual(order.version, 1)


class OneSidedChangeComparison(unittest.TestCase):
    """同一笔调拨请求的单侧改值对比。"""

    def setUp(self):
        self.sys_, self.desk = build_system()

    def test_revision_flips_reserve_to_rejection_with_warning(self):
        # 基线：班组 A 有一台 t=20 损坏，S(20)=0.75 < 0.9 -> 预留
        base = self.desk.decide(req("F-1", qty=2))
        self.assertEqual(base.status, RESERVED)
        self.assertEqual(self.desk.stock_of("W1"), 8)
        self.assertTrue(base.warnings)
        stock_after_reserve = 8

        # 只把关键时刻前的机组由“完好撤离”改判为“真实损坏”（更差），
        # 已出库的已签单据保持终态不动，留档当时估值
        self.desk.issue("F-1")
        report = self.sys_.apply_revision(TrackingRecord("A", "a1", 2, 10.0, FAILED))
        self.assertTrue(report["accepted"])
        self.assertEqual(base.status, ISSUED)
        self.assertEqual(self.desk.stock_of("W1"), stock_after_reserve)

        # 新申请对同一班组：存续进一步下降，预警被再次触发
        follow = self.desk.decide(req("F-2", qty=1, threshold=0.9))
        self.assertEqual(follow.status, RESERVED)
        self.assertTrue(follow.warnings)
        self.assertLess(
            follow.snapshot["min_survival"],
            base.snapshot["min_survival"],
        )

    def test_revision_upward_reverses_queued_then_reserved_order(self):
        # 阈值 0.7：基线 S(20)=0.75*0.5=0.375 < 0.7 -> 预留；
        # 把唯一的 t=20 损坏订正为完好撤离后，最低存续回到 0.75 >= 0.7 -> 扭转
        order = self.desk.decide(req("U-1", qty=4, threshold=0.7))
        self.assertEqual(order.status, RESERVED)
        self.assertEqual(self.desk.stock_of("W1"), 6)
        # 反向订正：班组 A 的 a3 损坏 -> 完好撤离，存续回升跨越阈值
        self.sys_.apply_revision(TrackingRecord("A", "a3", 2, 20.0, WITHDRAWN))
        self.assertEqual(order.status, REJECTED_HEALTHY)
        self.assertIn("无需备件", order.reason)
        # 预留叶片已退回
        self.assertEqual(self.desk.stock_of("W1"), 10)
        # 历史流转与当时快照留档
        statuses = [h["status"] for h in order.history]
        self.assertIn(RESERVED, statuses)
        self.assertEqual(statuses[-1], REJECTED_HEALTHY)
        self.assertIsNotNone(order.snapshot)

    def test_hold_survival_then_empty_stock_only(self):
        # 保住存续估值不变，单把区域仓库存扣空 -> 缺件队列，理由写清
        order = self.desk.decide(req("S-1", qty=2))
        self.assertEqual(order.status, RESERVED)
        self.desk.issue("S-1")
        # 新请求：库存只剩 8，直接扣空至不足
        self.desk.set_stock("W1", 1)
        queued = self.desk.decide(req("S-2", qty=2))
        self.assertEqual(queued.status, QUEUED_SHORT)
        self.assertIn("不足", queued.reason)
        self.assertEqual(self.desk.stock_of("W1"), 1)
        # 补货后自动恢复
        self.desk.set_stock("W1", 5)
        self.desk.refresh_all()
        self.assertEqual(queued.status, RESERVED)
        self.assertEqual(self.desk.stock_of("W1"), 3)

    def test_hold_survival_then_close_window_only(self):
        # 保住存续估值不变，单关大修窗口 -> 关窗队列
        order = self.desk.decide(req("W-1", qty=1))
        self.assertEqual(order.status, RESERVED)
        self.desk.close_window("farmX")
        # 已签单据不受影响
        self.assertEqual(order.status, RESERVED)
        # 新单据退入关窗队列
        queued = self.desk.decide(req("W-2", farm="farmX", qty=1))
        self.assertEqual(queued.status, QUEUED_CLOSED)
        self.assertIn("大修窗口关闭", queued.reason)
        self.assertEqual(self.desk.stock_of("W1"), 9)  # 仅 W-1 扣过
        # 另一开放风场合规单照常
        ok = self.desk.decide(req("W-3", farm="farmY", qty=2))
        self.assertEqual(ok.status, RESERVED)
        self.assertEqual(self.desk.stock_of("W1"), 7)

    def test_legacy_revision_does_not_disturb_orders(self):
        order = self.desk.decide(req("L-1", qty=1))
        self.assertEqual(order.status, RESERVED)
        before_snapshot = dict(order.snapshot)
        # 旧版晚到被拒，调拨状态与库存纹丝不动
        report = self.sys_.apply_revision(TrackingRecord("A", "a1", 1, 10.0, FAILED))
        self.assertFalse(report["accepted"])
        self.assertEqual(order.status, RESERVED)
        self.assertEqual(self.desk.stock_of("W1"), 9)
        self.assertEqual(order.snapshot, before_snapshot)


class ArchiveLookup(unittest.TestCase):
    def test_archive_keeps_version_and_estimate(self):
        sys_, desk = build_system()
        desk.decide(req("Z-1", qty=2))
        desk.issue("Z-1")
        desk.decide(req("Z-2", team="B"))
        archive = desk.archive()
        ids = [a["request_id"] for a in archive]
        self.assertEqual(ids, sorted(ids, key=str))
        z1 = next(a for a in archive if a["request_id"] == "Z-1")
        self.assertEqual(z1["status"], ISSUED)
        self.assertIsNotNone(z1["version"])
        self.assertIsNotNone(z1["snapshot"]["min_survival"])
        self.assertTrue(any(h["status"] == RESERVED for h in z1["history"]))
        # 翻查接口
        self.assertTrue(desk.has_order("Z-1"))
        self.assertEqual(desk.get_order("Z-2").status, REJECTED_HEALTHY)


if __name__ == "__main__":
    unittest.main(verbosity=2)
