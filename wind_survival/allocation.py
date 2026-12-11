"""备件仓调拨席。

依据班组在指定考察期内的存续估值、区域备件仓当天实余库存与目标风场
大修窗口开关，办理正式预留与出库。

决策管线（每笔调拨请求按序过闸）
--------------------------------
1. 幂等：同一请求号已处于预留/出库终态则原样返回，库存绝不重扣；
2. 班组不可评估（全无有效机组）→ 拒绝（不可评估）；
3. 目标风场大修窗口关闭 → 退入关窗队列，写清理由，不动库存；
4. 考察期内没有任何考察刻度 → 拒绝（无考察数据）；
5. 考察期最低存续估值仍不低于预警阈值 → 拒绝（班组状态良好，无需备件）；
6. 存续估值跌破阈值 → 触发预警；库存足够则正式预留并扣减实余，
   否则退入缺件队列并写清理由。

出库仅把“预留”推进为“出库”，不再二次扣减。已签调拨单连同当时的
系统版次与存续快照永久留档，晚到改判只影响未决单据，不篡改历史单。
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional

# 单据状态
RESERVED = "预留"
ISSUED = "出库"
QUEUED_SHORT = "缺件队列"
QUEUED_CLOSED = "关窗队列"
REJECTED_HEALTHY = "拒绝-状态良好"
REJECTED_NO_EVAL = "拒绝-无考察数据"
REJECTED_UNEVALUABLE = "拒绝-班组不可评估"

# 终态：已出库的已签单据永久留档、幂等返回，晚到改判不再触碰
FINAL_STATES = frozenset((ISSUED,))
# 预留仍是未决单据：条件变化（晚到改判、库存、窗口）后允许重新过闸，
# 库存的退回与重扣由 refresh/decide 配对处理，保证不重扣
OPEN_STATES = frozenset(
    (
        RESERVED,
        QUEUED_SHORT,
        QUEUED_CLOSED,
        REJECTED_HEALTHY,
        REJECTED_NO_EVAL,
        REJECTED_UNEVALUABLE,
    )
)


class AllocationRequest:
    """一笔备件调拨申请。

    阈值 ``survival_threshold``：考察期 [eval_start, eval_end] 内最低存续
    估值低于该值才认定该班需要备件（触发预警并争取预留）。
    """

    __slots__ = (
        "request_id",
        "team",
        "warehouse",
        "target_farm",
        "eval_start",
        "eval_end",
        "quantity",
        "survival_threshold",
    )

    def __init__(
        self,
        request_id,
        team,
        warehouse,
        target_farm,
        eval_start: float,
        eval_end: float,
        quantity: int,
        survival_threshold: float,
    ):
        self.request_id = request_id
        self.team = team
        self.warehouse = warehouse
        self.target_farm = target_farm
        self.eval_start = float(eval_start)
        self.eval_end = float(eval_end)
        self.quantity = int(quantity)
        self.survival_threshold = float(survival_threshold)


class Order:
    """调拨单（含历次状态流转、版次与存续快照留档）。"""

    __slots__ = (
        "request_id",
        "team",
        "warehouse",
        "target_farm",
        "quantity",
        "threshold",
        "status",
        "reason",
        "snapshot",
        "version",
        "history",
        "warnings",
    )

    def __init__(self, req: AllocationRequest):
        self.request_id = req.request_id
        self.team = req.team
        self.warehouse = req.warehouse
        self.target_farm = req.target_farm
        self.quantity = req.quantity
        self.threshold = req.survival_threshold
        self.status: Optional[str] = None
        self.reason = ""
        self.snapshot: Optional[dict] = None
        self.version: Optional[int] = None
        self.history: List[dict] = []
        self.warnings: List[str] = []

    def archive_entry(self) -> dict:
        """留档条目：版次、状态、理由、存续快照齐备可查。"""
        return {
            "request_id": self.request_id,
            "team": self.team,
            "warehouse": self.warehouse,
            "target_farm": self.target_farm,
            "quantity": self.quantity,
            "status": self.status,
            "reason": self.reason,
            "version": self.version,
            "snapshot": dict(self.snapshot) if self.snapshot else None,
            "warnings": list(self.warnings),
            "history": list(self.history),
        }

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return (
            f"Order({self.request_id!r}, team={self.team!r}, "
            f"status={self.status!r}, version={self.version}, reason={self.reason!r})"
        )


# 存续快照提供器：(班组, 起点, 终点) -> 快照 dict 或 None（不可评估）
SurvivalProvider = Callable[[object, float, float], Optional[dict]]


class SparesDesk:
    """调拨席：持有各区域仓实余库存、大修窗口开关与全部单据。"""

    def __init__(self, survival_provider: SurvivalProvider):
        self._provider = survival_provider
        self._stock: Dict[object, int] = {}
        self._open_windows: set = set()
        self._orders: Dict[object, Order] = {}
        self._version = 0
        self.warnings: List[dict] = []

    # ---- 仓配基础数据维护 -------------------------------------------------
    def set_stock(self, warehouse, blades: int) -> None:
        if blades < 0:
            raise ValueError("库存不得为负")
        self._stock[warehouse] = int(blades)

    def stock_of(self, warehouse) -> int:
        return self._stock.get(warehouse, 0)

    def open_window(self, target_farm) -> None:
        self._open_windows.add(target_farm)

    def close_window(self, target_farm) -> None:
        self._open_windows.discard(target_farm)

    def window_is_open(self, target_farm) -> bool:
        return target_farm in self._open_windows

    @property
    def version(self) -> int:
        return self._version

    # ---- 决策 -------------------------------------------------------------
    def decide(self, req: AllocationRequest) -> Order:
        """对一笔申请过闸；终态单据幂等返回。"""
        existing = self._orders.get(req.request_id)
        if existing is not None and existing.status in FINAL_STATES:
            return existing

        order = existing if existing is not None else Order(req)
        self._orders[req.request_id] = order
        self._version += 1
        order.version = self._version
        prev_status = order.status

        # 重入一张仍是预留态的未决单：先退回旧预留，后续若仍需备件
        # 会在同一轮重新扣减，保证任何路径下库存净扣至多一次。
        if prev_status == RESERVED:
            self._stock[req.warehouse] = self.stock_of(req.warehouse) + req.quantity

        snapshot = self._provider(req.team, req.eval_start, req.eval_end)

        # 闸 2：班组不可评估
        if snapshot is None:
            self._set(order, REJECTED_UNEVALUABLE, "班组无任何有效机组，标作不可评估，严禁借邻班充数")
            return order

        # 闸 3：大修窗口
        if not self.window_is_open(req.target_farm):
            self._set(
                order,
                QUEUED_CLOSED,
                f"目标风场 {req.target_farm!r} 大修窗口关闭，退入关窗队列",
                snapshot,
            )
            return order

        # 闸 4：考察期无刻度
        if snapshot["ticks"] <= 0:
            self._set(order, REJECTED_NO_EVAL, "指定考察期内没有考察刻度，无法形成存续估值")
            return order

        # 闸 5/6：存续估值与预警阈值
        min_s = snapshot["min_survival"]
        if min_s >= req.survival_threshold:
            self._set(
                order,
                REJECTED_HEALTHY,
                f"考察期最低存续 {min_s:.6f} 不低于阈值 {req.survival_threshold:.6f}，无需备件",
                snapshot,
            )
            return order

        warning_msg = (
            f"预警：班组 {req.team!r} 考察期最低存续 {min_s:.6f} "
            f"跌破阈值 {req.survival_threshold:.6f}，需备件 {req.quantity} 片"
        )
        order.warnings.append(warning_msg)
        self.warnings.append(
            {"version": self._version, "request_id": req.request_id, "message": warning_msg}
        )

        available = self.stock_of(req.warehouse)
        if available < req.quantity:
            self._set(
                order,
                QUEUED_SHORT,
                f"区域仓 {req.warehouse!r} 实余 {available} 片，不足申请 {req.quantity} 片，退入缺件队列",
                snapshot,
            )
            return order

        # 走到这里说明当前需要备件。普通路径此前未扣过库存；refresh 路径
        # 已在重判前把旧预留退回仓库。故统一按当前实余扣减一次，
        # 由 refresh 的“先退后扣”配对保证净效果不重扣。
        self._stock[req.warehouse] = available - req.quantity
        self._set(
            order,
            RESERVED,
            f"已在区域仓 {req.warehouse!r} 正式预留 {req.quantity} 片，扣减后实余 {self.stock_of(req.warehouse)} 片",
            snapshot,
        )
        return order

    def issue(self, request_id) -> Order:
        """预留单出库；不二次扣减库存。"""
        order = self._orders.get(request_id)
        if order is None:
            raise KeyError(f"未知调拨请求 {request_id!r}")
        if order.status == ISSUED:
            return order  # 幂等
        if order.status != RESERVED:
            raise ValueError(f"单据 {request_id!r} 当前状态 {order.status!r}，不可出库")
        self._version += 1
        order.version = self._version
        self._set_status(order, ISSUED, "正式出库，库存已在预留时扣减，此处不重复扣减")
        return order

    def refresh_team(self, team) -> List[Order]:
        """单机晚到改判后，重判该班组全部未决单据（已出库单据不动）。

        旧预留的退回与可能的重新扣减统一在 :meth:`decide` 内配对完成。
        """
        touched: List[Order] = []
        for order in list(self._orders.values()):
            if order.team != team or order.status in FINAL_STATES:
                continue
            self.decide(self._rebuild_request(order))
            touched.append(order)
        return touched

    def refresh_all(self) -> List[Order]:
        """库存/窗口变化后重判全部未决单据。已出库单据不参与。"""
        seen = set()
        touched: List[Order] = []
        for order in list(self._orders.values()):
            if order.status in FINAL_STATES or order.request_id in seen:
                continue
            seen.add(order.request_id)
            self.decide(self._rebuild_request(order))
            touched.append(order)
        return touched

    # ---- 查询/留档 --------------------------------------------------------
    def get_order(self, request_id) -> Order:
        return self._orders[request_id]

    def has_order(self, request_id) -> bool:
        return request_id in self._orders

    def archive(self) -> List[dict]:
        """全部单据（含历史版次与估值快照）留档，按请求号确定性排列。"""
        return [self._orders[k].archive_entry() for k in sorted(self._orders, key=str)]

    def warnings_for(self, request_id) -> List[str]:
        return list(self._orders[request_id].warnings)

    # ---- 内部 -------------------------------------------------------------
    def _rebuild_request(self, order: Order) -> AllocationRequest:
        # 从单据反重建申请参数（阈值与考察期随单留档）
        snap_start = order.snapshot["interval_start"] if order.snapshot else 0.0
        snap_end = order.snapshot["interval_end"] if order.snapshot else 0.0
        return AllocationRequest(
            order.request_id,
            order.team,
            order.warehouse,
            order.target_farm,
            snap_start,
            snap_end,
            order.quantity,
            order.threshold,
        )

    def _set(self, order: Order, status: str, reason: str, snapshot: Optional[dict] = None) -> None:
        if snapshot is not None:
            order.snapshot = snapshot
        self._set_status(order, status, reason)

    def _set_status(self, order: Order, status: str, reason: str) -> None:
        order.status = status
        order.reason = reason
        order.history.append(
            {"version": self._version, "status": status, "reason": reason}
        )
