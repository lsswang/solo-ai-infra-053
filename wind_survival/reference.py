"""独立双精度参照实现。

与 :mod:`wind_survival.engine` 刻意采用不同代码路径：不做排序后扫描，
而是对每个考察刻度朴素遍历全部机组，用字典聚集同刻事件，逐刻度独立
重算在测数与 KM 乘子。全部运算使用 Python 原生 float（IEEE-754 双精度）。
测试套件以本模块为“独立双精度事件参照”，要求生产引擎逐点绝对偏差
不超过 1e-9。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from .model import FAILED, TeamStore, TrackingRecord


def reference_team_curve(
    records: Sequence[TrackingRecord],
    ticks: Sequence[float],
) -> Optional[Tuple[List[int], List[float]]]:
    """朴素参照：逐刻度全表扫描。

    入参为该班组**已完成新版压制**后的有效记录（每台机组一条最新态）。
    返回 ``(在测数列表, 存续比例列表)``；无有效机组返回 ``None``。
    """
    if not records:
        return None

    total = len(records)
    n_at_risk: List[int] = []
    survival: List[float] = []

    # 朴素实现：先按时刻聚集事件（字典），再逐刻度独立结算。
    # 与生产引擎采用同一右连续阶跃约定：
    #   n(t)   = 观察时长 >= t 的机组数（同刻事件结算前仍在风险集内）
    #   S(t)   = S_prev * (n(t) - f(t)) / n(t)，f(t) 为同刻损坏数
    #   结算后同刻损/撤机组退出风险集；风险集耗尽后 S 冻结。
    events: Dict[float, List[int]] = {}
    for r in records:
        events.setdefault(r.duration, []).append(r.outcome)

    s_km = 1.0
    for t in ticks:
        at_risk = 0
        for r in records:
            if r.duration >= t:
                at_risk += 1

        failures_at_t = 0
        bucket = events.get(t)
        if bucket:
            failures_at_t = sum(1 for o in bucket if o == FAILED)

        if failures_at_t > 0:
            # 与引擎同一数学定义，但这里是独立写出的朴素表达式
            s_km = s_km * ((at_risk - failures_at_t) / at_risk)

        n_at_risk.append(at_risk)
        survival.append(s_km)

    return n_at_risk, survival


def _latest_only(records: Sequence[TrackingRecord]) -> List[TrackingRecord]:
    """独立实现的新版压制（不经过 TeamStore），保证参照路径独立。

    调用方已按班组分组，故这里按机组号保留最新合法修订版；
    非法记录一律剔除。
    """
    latest: Dict[object, TrackingRecord] = {}
    for r in records:
        if not r.is_valid():
            continue
        old = latest.get(r.unit)
        if old is None or r.revision > old.revision:
            latest[r.unit] = r
    return list(latest.values())


def reference_evaluate(
    records: Sequence[TrackingRecord],
    ticks: Sequence[float],
) -> Dict[object, Optional[Tuple[List[int], List[float]]]]:
    """对原始记录流（可含旧版、乱序、分批拼接）做全量参照评估。"""
    by_team: Dict[object, List[TrackingRecord]] = {}
    for r in records:
        by_team.setdefault(r.team, []).append(r)

    out: Dict[object, Optional[Tuple[List[int], List[float]]]] = {}
    for team, team_records in by_team.items():
        # 班组内独立做新版压制，机组号只在班组内唯一
        latest = _latest_only(team_records)
        out[team] = reference_team_curve(latest, ticks)
    return out
