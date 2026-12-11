"""领域模型与紧凑存储。

结局语义（右删失存续分析，Kaplan–Meier 约定）：

- ``FAILED``    真实损坏 —— 事件（failure event），风险集在该时刻减一且乘上 KM 因子；
- ``WITHDRAWN`` 完好撤离（移机/计划大修提前撤出观察）—— 右删失，只退出风险集，
  绝不记作损坏，也不得继续留在后续时刻的在测基数里；
- ``RUNNING``   全程在运 —— 一直留在风险集中（直到考察刻度末端）。

存储策略（方案 B：紧凑存放各机组最新态，改判时局部重算该班整条曲线）
--------------------------------------------------------------------
每条机组只保留**最新合法修订版**。按班组各持一个字典，键为机组号，值为
紧凑三元组列表 ``[修订版, 观察时长, 结局]``。旧版晚到时被直接丢弃，
绝不抹除已确认的新版；非法记录（时长为负或结局未知）不入库。
"""

from __future__ import annotations

from array import array
from typing import Dict, Iterable, List, Optional, Tuple

# 结局常量。0 为真实损坏（事件），1 为完好撤离（右删失），2 为全程在运。
FAILED = 0
WITHDRAWN = 1
RUNNING = 2

OUTCOME_NAMES = {
    FAILED: "真实损坏",
    WITHDRAWN: "完好撤离",
    RUNNING: "全程在运",
}

_VALID_OUTCOMES = frozenset((FAILED, WITHDRAWN, RUNNING))

# 紧凑三元组在列表中的下标
SLOT_REVISION = 0
SLOT_DURATION = 1
SLOT_OUTCOME = 2


class TrackingRecord:
    """一条叶片跟踪明细（不可变值对象）。

    字段
    ----
    team:     风场班组标识（可比较、可哈希）
    unit:     机组号（同一班组内唯一标识一台机组）
    revision: 修订版号，越大越新；同机组只认最新合法修订版
    duration: 观察时长（小时，非负双精度）
    outcome:  FAILED / WITHDRAWN / RUNNING
    """

    __slots__ = ("team", "unit", "revision", "duration", "outcome")

    def __init__(self, team, unit, revision: int, duration: float, outcome: int):
        self.team = team
        self.unit = unit
        self.revision = int(revision)
        self.duration = float(duration)
        self.outcome = int(outcome)

    def is_valid(self) -> bool:
        """合法记录：时长非负、结局已知、修订版为正整数。"""
        return (
            self.revision > 0
            and self.duration >= 0.0
            and self.outcome in _VALID_OUTCOMES
        )

    def scaled(self, factor: float) -> "TrackingRecord":
        """观察时长整体乘以正比例因子（用于时长正反换算不变性检验）。"""
        return TrackingRecord(
            self.team,
            self.unit,
            self.revision,
            self.duration * factor,
            self.outcome,
        )

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return (
            f"TrackingRecord(team={self.team!r}, unit={self.unit!r}, "
            f"rev={self.revision}, duration={self.duration}, "
            f"outcome={OUTCOME_NAMES.get(self.outcome, self.outcome)})"
        )


class TeamStore:
    """单个风场班组的机组最新态紧凑存储。

    内部用字典 ``unit -> [revision, duration, outcome]``。字典只保留每台机组
    一个槽位，旧版晚到即丢弃；班组全无有效机组时 :meth:`is_evaluable` 为假，
    评估层据此标作“不可评估”，严禁借邻班充数。
    """

    __slots__ = ("team_id", "_units", "valid_seen", "rejected_legacy", "rejected_invalid")

    def __init__(self, team_id):
        self.team_id = team_id
        self._units: Dict[object, List] = {}
        # 过程计量，便于审计
        self.valid_seen = 0
        self.rejected_legacy = 0
        self.rejected_invalid = 0

    def ingest(self, record: TrackingRecord) -> bool:
        """接收一条记录。

        - 非法记录 → 拒绝并计数；
        - 机组已存在且新版不新于已确认版 → 旧版晚到，拒绝并计数，
          已确认新版不被抹除；
        - 否则写入/覆盖为最新合法修订版。

        返回 True 表示机组最新态发生变化（需重算该班曲线）。
        """
        if record.team != self.team_id or not record.is_valid():
            self.rejected_invalid += 1
            return False

        slot = self._units.get(record.unit)
        if slot is not None:
            if record.revision < slot[SLOT_REVISION]:
                # 旧版晚到：不可抹去已确认新版
                self.rejected_legacy += 1
                return False
            if record.revision == slot[SLOT_REVISION]:
                # 同版重复：合法数据不应出现；保留先到者并确定性拒绝后者，
                # 保证与到达顺序、分批方式无关
                self.rejected_legacy += 1
                return False

        self._units[record.unit] = [record.revision, record.duration, record.outcome]
        self.valid_seen += 1
        return True

    def is_evaluable(self) -> bool:
        return bool(self._units)

    def __len__(self) -> int:
        return len(self._units)

    def latest_states(self) -> Tuple[array, array, array]:
        """导出现有全部机组的最新态，返回三个并列的紧凑数组。

        三个数组按同一个键 ``(duration, outcome, unit)`` 一次性排序，
        保证下标严格对齐，且顺序与到达顺序、分批方式无关。
        """
        items = sorted(
            self._units.items(),
            key=lambda kv: (kv[1][SLOT_DURATION], kv[1][SLOT_OUTCOME], kv[0]),
        )
        durations = array("d", (slot[SLOT_DURATION] for _, slot in items))
        outcomes = array("b", (slot[SLOT_OUTCOME] for _, slot in items))
        revisions = array("q", (slot[SLOT_REVISION] for _, slot in items))
        return durations, outcomes, revisions

    def units_snapshot(self) -> List[Tuple[object, int, float, int]]:
        """审计用：(机组号, 修订版, 时长, 结局) 列表。"""
        return [
            (unit, slot[SLOT_REVISION], slot[SLOT_DURATION], slot[SLOT_OUTCOME])
            for unit, slot in self._units.items()
        ]

    def revision_of(self, unit) -> Optional[int]:
        slot = self._units.get(unit)
        return None if slot is None else slot[SLOT_REVISION]


def iter_teams(stores: Iterable[TeamStore]):
    """按班组标识确定性排序，杜绝分批顺序影响班组次序。"""
    return sorted(stores, key=lambda s: s.team_id)
