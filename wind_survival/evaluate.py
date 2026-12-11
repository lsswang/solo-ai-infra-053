"""对外门面 :class:`WeatherabilitySystem`。

职责
----
* 流式接收跟踪明细（支持任意分批与到达顺序，内部按班组做新版压制）；
* 维护固定考察刻度网格（去重排序），保证多轮评估同格；
* 全量评估各班组在测数与存续比例，并给出确定性班组次序；
* 单机晚到修订：旧版丢弃 / 新版覆盖，仅重算受影响班组整条曲线，
  并联动刷新调拨席未决单据；
* 为调拨席提供考察期存续快照（在测数、最低/最高/平均存续、刻度数）。

班组次序确定性规则
------------------
以考察期内平均存续估值升序（更需要备件的班组在前），班组标识升序为
稳定的并列裁决键；不可评估班组单列于末尾。该次序只依赖数据本身，
与到达顺序、工作分批、时长正比例换算完全无关。
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .allocation import SparesDesk
from .engine import team_curve
from .model import TeamStore, TrackingRecord


class EvaluationResult:
    """一次全量评估的结果。"""

    __slots__ = ("ticks", "curves", "ranking", "unevaluable", "stats")

    def __init__(self, ticks, curves, ranking, unevaluable, stats):
        self.ticks = ticks                              # array('d')
        self.curves = curves                            # team -> (n数组, S数组) 或 None
        self.ranking = ranking                          # [(team, 平均存续), ...] 可评估班组
        self.unevaluable = unevaluable                  # [team, ...]
        self.stats = stats                              # 过程统计

    def curve_of(self, team):
        return self.curves.get(team)

    def is_evaluable(self, team) -> bool:
        return self.curves.get(team) is not None


class WeatherabilitySystem:
    """离线耐候评估系统（含调拨席挂接点）。"""

    def __init__(self):
        self._stores: Dict[object, TeamStore] = {}
        self._tick_set: set = set()
        self._ticks = None
        self._fixed_grid = False
        self._curves: Dict[object, Optional[Tuple]] = {}
        self._dirty: set = set()
        self.spares: Optional[SparesDesk] = None
        self.ingest_count = 0

    # ---- 接收 -------------------------------------------------------------
    def attach_spares(self, desk: SparesDesk) -> None:
        self.spares = desk

    def ingest(self, records: Iterable[TrackingRecord]) -> List[object]:
        """流式接收一批记录，返回发生最新态变化的班组列表。"""
        changed: set = set()
        for r in records:
            store = self._stores.get(r.team)
            if store is None:
                store = TeamStore(r.team)
                self._stores[r.team] = store
            self.ingest_count += 1
            if store.ingest(r):
                self._tick_set.add(r.duration)
                self._dirty.add(r.team)
                changed.add(r.team)
        # 固定网格模式（set_fixed_grid 设定）下网格不随摄入失效；
        # 自由网格模式才清空缓存，下次评估时按全部时长重建。
        if self._ticks is not None and not self._fixed_grid:
            self._ticks = None
        return sorted(changed, key=str)

    def ingest_scaled(self, records: Iterable[TrackingRecord], factor: float) -> List[object]:
        """时长整体乘以正比例因子后接收（时长换算不变性检验入口）。"""
        return self.ingest(r.scaled(factor) for r in records)

    # ---- 刻度网格 ---------------------------------------------------------
    @property
    def ticks(self) -> Sequence[float]:
        if self._ticks is None:
            self._ticks = sorted(self._tick_set)
        return self._ticks

    def set_fixed_grid(self, ticks: Iterable[float]) -> None:
        """压测等场景使用固定网格；后续评估始终在同一网格上取值。

        固定网格不随新摄入记录扩张，晚到时刻落在网格点之间时按既有
        刻度取值，保证多轮评估与单机刷新同格。
        """
        self._ticks = sorted(set(float(t) for t in ticks))
        self._tick_set = set(self._ticks)
        self._fixed_grid = True
        self._dirty.update(self._stores.keys())

    # ---- 评估 -------------------------------------------------------------
    def evaluate(self) -> EvaluationResult:
        ticks = self.ticks
        curves: Dict[object, Optional[Tuple]] = {}
        ranking: List[Tuple[object, float]] = []
        unevaluable: List[object] = []
        stats = {"legacy_rejected": 0, "invalid_rejected": 0, "teams": len(self._stores)}

        for team in sorted(self._stores, key=str):
            store = self._stores[team]
            stats["legacy_rejected"] += store.rejected_legacy
            stats["invalid_rejected"] += store.rejected_invalid
            if not store.is_evaluable():
                curves[team] = None
                unevaluable.append(team)
                continue
            durations, outcomes, _ = store.latest_states()
            curves[team] = team_curve(durations, outcomes, ticks)
            _, surv = curves[team]
            mean_s = sum(surv) / len(surv) if surv else 0.0
            ranking.append((team, mean_s))

        ranking.sort(key=lambda item: (item[1], str(item[0])))
        unevaluable.sort(key=str)
        self._curves = curves
        self._dirty.clear()
        return EvaluationResult(ticks, curves, ranking, unevaluable, stats)

    def reevaluate_team(self, team) -> None:
        """仅重算单个班组的曲线（晚到改判的局部更新）。"""
        store = self._stores.get(team)
        ticks = self.ticks
        if store is None or not store.is_evaluable():
            self._curves[team] = None
        else:
            durations, outcomes, _ = store.latest_states()
            self._curves[team] = team_curve(durations, outcomes, ticks)
        self._dirty.discard(team)

    # ---- 晚到修订 ---------------------------------------------------------
    def apply_revision(self, record: TrackingRecord) -> dict:
        """处理一条单机晚到修订。

        返回 ``{"accepted": bool, "reason": str, "team": team}``。
        旧版晚到一律拒绝且不触发任何重算；合法新版覆盖后仅重算该班曲线，
        并联动刷新该班在调拨席上的未决单据。
        """
        store = self._stores.get(record.team)
        if store is None:
            store = TeamStore(record.team)
            self._stores[record.team] = store
        before_rev = store.revision_of(record.unit)
        changed = store.ingest(record)
        if not changed:
            if not record.is_valid():
                reason = "非法记录（时长为负或结局未知），拒绝"
            else:
                reason = (
                    f"旧版晚到（记录版 {record.revision} <= 已确认版 {before_rev}），"
                    "不得抹去已确认新版"
                )
            return {"accepted": False, "reason": reason, "team": record.team}

        self._tick_set.add(record.duration)
        if not self._fixed_grid:
            # 自由网格：新时刻可能引入新刻度，清空缓存待下次评估重建
            self._ticks = None
        # 固定网格：不扩格，新时刻落在网格点之间按既有刻度取值
        self.reevaluate_team(record.team)
        touched: List = []
        if self.spares is not None:
            touched = self.spares.refresh_team(record.team)
        return {
            "accepted": True,
            "reason": f"新版 {record.revision} 已覆盖旧版 {before_rev}",
            "team": record.team,
            "touched_orders": [o.request_id for o in touched],
        }

    # ---- 调拨快照提供器 ---------------------------------------------------
    def survival_snapshot(self, team, interval_start: float, interval_end: float) -> Optional[dict]:
        """供调拨席调用：返回考察期内存续估值快照；不可评估返回 None。"""
        curve = self._curves.get(team)
        if curve is None:
            # 可能尚未全量评估过
            if team not in self._stores or not self._stores[team].is_evaluable():
                return None
            self.reevaluate_team(team)
            curve = self._curves.get(team)
            if curve is None:
                return None

        ticks = self.ticks
        n_at_risk, surv = curve
        lo = bisect_left(ticks, float(interval_start))
        hi = bisect_right(ticks, float(interval_end))
        if hi <= lo:
            return {
                "team": team,
                "interval_start": float(interval_start),
                "interval_end": float(interval_end),
                "ticks": 0,
                "min_survival": 1.0,
                "max_survival": 1.0,
                "mean_survival": 1.0,
                "min_at_risk": 0,
                "max_at_risk": 0,
            }

        window = list(surv[lo:hi])
        n_window = list(n_at_risk[lo:hi])
        return {
            "team": team,
            "interval_start": float(interval_start),
            "interval_end": float(interval_end),
            "ticks": len(window),
            "min_survival": min(window),
            "max_survival": max(window),
            "mean_survival": sum(window) / len(window),
            "min_at_risk": min(n_window),
            "max_at_risk": max(n_window),
        }

    # ---- 审计 -------------------------------------------------------------
    def teams(self) -> List[object]:
        return sorted(self._stores, key=str)

    def store_of(self, team) -> TeamStore:
        return self._stores[team]

    def current_ranking(self) -> List[Tuple[object, float]]:
        """基于当前曲线给出班组（平均存续升序、班组标识升序裁决）。"""
        return self._ranking_from_curves()

    def _ranking_from_curves(self) -> List[Tuple[object, float]]:
        ranking: List[Tuple[object, float]] = []
        for team, curve in self._curves.items():
            if curve is None:
                continue
            _, surv = curve
            ranking.append((team, sum(surv) / len(surv) if surv else 0.0))
        ranking.sort(key=lambda item: (item[1], str(item[0])))
        return ranking
