"""高原风电合成叶片耐候评估、单机修订与备件调拨软件包。

模块划分
--------
- ``model``      : 跟踪记录、结局常量、按班组紧凑存放的机组最新态存储
- ``reference``  : 独立双精度参照实现（朴素算法，独立代码路径）
- ``engine``     : 生产评估引擎（有序事件扫描 + 单机改判后班组曲线重算）
- ``allocation`` : 区域备件仓库存、大修窗口、预留/出库/排队/留档
- ``evaluate``   : 对外门面（批接收、全量评估、晚到修订、班组次序）
- ``perf``       : 185,000 台次 / 96 班组 / 1,920 刻度压测与内存计量
"""

from .model import FAILED, WITHDRAWN, RUNNING, OUTCOME_NAMES, TrackingRecord, TeamStore
from .evaluate import WeatherabilitySystem, EvaluationResult
from .allocation import SparesDesk, AllocationRequest, Order
from .reference import reference_team_curve, reference_evaluate

__all__ = [
    "FAILED",
    "WITHDRAWN",
    "RUNNING",
    "OUTCOME_NAMES",
    "TrackingRecord",
    "TeamStore",
    "WeatherabilitySystem",
    "EvaluationResult",
    "SparesDesk",
    "AllocationRequest",
    "Order",
    "reference_team_curve",
    "reference_evaluate",
]
