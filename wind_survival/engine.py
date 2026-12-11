"""生产评估引擎。

在测数与存续比例的严格语义（右删失 / Kaplan–Meier）
--------------------------------------------------
结局分为两类统计性质：

* 真实损坏（FAILED）——事件；
* 完好撤离（WITHDRAWN）与全程在运（RUNNING）——右删失，于各自观察时长
  所在时刻结算后退出风险集，**绝不进入 KM 乘子**。两者业务含义不同
  （提前撤出 vs 观察期末仍在运），但对在测数/存续比例同为删失处理；
  在运机组在其观察期内全程占据在测基数。

给定考察时刻 t（刻度按升序唯一排列）：

* 在测数 n(t) = 观察时长 **大于等于** t 的机组台数。时长严格小于 t 的
  机组（无论损坏还是撤离）均已退出风险集，撤离机组不得继续留在基数里；
* 存续比例 S(t) 采用时刻 t 事件结算后的阶跃值（右连续阶跃约定）：
  同一时刻若有 f 台真实损坏、当前在测 n 台，则
  ``S(t) = S_prev * (n - f) / n``；同刻的完好撤离只减基数、不进乘子，
  因此“同刻既损又撤”得到忠实区分；
* 风险集耗尽后的长尾归零段：n(t)=0，S 冻结在最后一个值（不再乘任何因子）。

实现：各班组按 (时长, 结局) 排序终端事件后单次线性扫描，复杂度
O(U log U + T)；单机改判后仅重算该班组整条曲线，不触碰其他班组。
"""

from __future__ import annotations

from array import array
from typing import Dict, Optional, Sequence, Tuple

from .model import FAILED, TeamStore


def build_tick_grid(records_duration_iterable, *, resolution: Optional[int] = None) -> array:
    """由观察时长构造升序唯一的考察刻度网格。

    ``records_duration_iterable`` 产出时长（双精度）。去重排序后即为全部
    事件时刻；评估门面也可直接传入固定网格以保证多轮评估同格。
    """
    unique = sorted(set(records_duration_iterable))
    ticks = array("d", unique)
    return ticks


def team_curve(
    durations: array,
    outcomes: array,
    ticks: Sequence[float],
) -> Optional[Tuple[array, array]]:
    """计算一个班组在全部考察刻度上的 (在测数, 存续比例)。

    参数为 :meth:`TeamStore.latest_states` 导出的并列紧凑数组。
    班组无有效机组时返回 ``None``，由上层标作不可评估。
    """
    total = len(durations)
    if total == 0:
        return None

    # 全部机组都在各自观察时长处成为终端点；只有 FAILED 进 KM 乘子，
    # WITHDRAWN / RUNNING 仅退出风险集（右删失）。
    # 输入数组已由 TeamStore 按同一键排序且下标对齐，这里再按
    # (时长, 结局) 确定性重排，绝不分别排序两个数组。
    paired = sorted(
        ((durations[i], outcomes[i]) for i in range(total)),
        key=lambda p: (p[0], p[1]),
    )
    k_terms = len(paired)

    n_at_risk = array("q", [0]) * len(ticks)
    survival = array("d", [0.0]) * len(ticks)

    n_risk = total
    j = 0
    s_km = 1.0

    for i, t in enumerate(ticks):
        # 观察时长严格小于 t 的机组已退出风险集（损/撤一致处理基数）
        while j < k_terms and paired[j][0] < t:
            n_risk -= 1
            j += 1

        # 聚集同一时刻的事件：f 损坏、c 完好撤离
        f = 0
        c = 0
        k = j
        while k < k_terms and paired[k][0] == t:
            if paired[k][1] == FAILED:
                f += 1
            else:
                c += 1
            k += 1

        if f > 0:
            # n_risk 包含本刻事件机组；同刻撤离不进乘子
            s_km *= (n_risk - f) / n_risk

        n_at_risk[i] = n_risk
        survival[i] = s_km

        # 本刻终端机组结算后退出风险集
        n_risk -= f + c
        j = k

    return n_at_risk, survival


def evaluate_stores(
    stores: Sequence[TeamStore],
    ticks: Sequence[float],
) -> Dict[object, Optional[Tuple[array, array]]]:
    """全量评估：返回班组 -> (在测数数组, 存续比例数组) 或 None（不可评估）。"""
    result: Dict[object, Optional[Tuple[array, array]]] = {}
    for store in stores:
        if not store.is_evaluable():
            result[store.team_id] = None
            continue
        durations, outcomes, _ = store.latest_states()
        result[store.team_id] = team_curve(durations, outcomes, ticks)
    return result
