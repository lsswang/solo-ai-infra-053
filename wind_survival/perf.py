"""压测数据生成与性能/内存计量。

规模参数对齐硬指标：185,000 台次记录、96 个风场班组、至多 1,920 个
时间刻度，并叠加单机晚到改判。生成器使用确定性 LCG（无第三方依赖），
支持把记录流按任意分批与到达顺序喂入系统，以验证重排分批不变性。
"""

from __future__ import annotations

import os
import resource
import time
from array import array
from typing import Iterator, List, Sequence

from .model import FAILED, RUNNING, WITHDRAWN, TrackingRecord

N_RECORDS = 185_000
N_TEAMS = 96
N_TICKS = 1_920


class Lcg:
    """确定性线性同余生成器（Numerical Recipes 常数）。"""

    __slots__ = ("_state",)

    def __init__(self, seed: int = 20261210):
        self._state = seed & 0xFFFFFFFFFFFFFFFF

    def next_u64(self) -> int:
        self._state = (self._state * 6364136223846793005 + 1442695) & 0xFFFFFFFFFFFFFFFF
        return self._state

    def randrange(self, n: int) -> int:
        return self.next_u64() % n

    def random(self) -> float:
        return self.next_u64() / float(1 << 64)


def fixed_tick_grid(n_ticks: int = N_TICKS, horizon: float = 2000.0) -> array:
    """等间距固定网格：0 .. horizon，共 n_ticks 个刻度。"""
    if n_ticks <= 1:
        return array("d", [0.0])
    step = horizon / (n_ticks - 1)
    return array("d", (i * step for i in range(n_ticks)))


def generate_records(
    n_records: int = N_RECORDS,
    n_teams: int = N_TEAMS,
    *,
    seed: int = 20261210,
) -> List[TrackingRecord]:
    """生成压测记录流。

    布局：每台机组先有 1 条基线版（revision=1）；再抽约 12% 机组追加
    revision=2 的新版（晚到改判），另抽约 2% 追加 revision=3；并注入
    少量非法记录与旧版晚到记录（revision 更小），用于验证拒收路径。
    """
    rng = Lcg(seed)
    records: List[TrackingRecord] = []
    grid = fixed_tick_grid(N_TICKS)

    base_units = n_records
    for idx in range(base_units):
        team = idx % n_teams
        unit = idx // n_teams
        # 时长直接取固定网格点，避免事件时刻落在网格点之间而对不上刻度
        duration = grid[rng.randrange(N_TICKS)]
        roll = rng.random()
        if roll < 0.45:
            outcome = FAILED
        elif roll < 0.75:
            outcome = WITHDRAWN
        else:
            outcome = RUNNING
        records.append(TrackingRecord(team, unit, 1, duration, outcome))

    # 晚到新版（先不打乱，模拟“晚到”语义在测试中单独控制）
    n_rev2 = int(base_units * 0.12)
    n_rev3 = int(base_units * 0.02)
    picked: set = set()

    def draw_unique():
        idx = rng.randrange(base_units)
        while idx in picked:
            idx = rng.randrange(base_units)
        picked.add(idx)
        return idx

    for _ in range(n_rev2):
        idx = draw_unique()
        team = idx % n_teams
        unit = idx // n_teams
        duration = grid[rng.randrange(N_TICKS)]
        outcome = rng.randrange(3)
        records.append(TrackingRecord(team, unit, 2, duration, outcome))
    for _ in range(n_rev3):
        idx = draw_unique()
        team = idx % n_teams
        unit = idx // n_teams
        duration = grid[rng.randrange(N_TICKS)]
        outcome = rng.randrange(3)
        records.append(TrackingRecord(team, unit, 3, duration, outcome))

    # 非法记录（负时长 / 未知结局）
    for _ in range(64):
        idx = rng.randrange(base_units)
        team = idx % n_teams
        unit = idx // n_teams
        bad = TrackingRecord(team, unit, 5, -1.0, FAILED)
        records.append(bad)
    for _ in range(64):
        idx = rng.randrange(base_units)
        team = idx % n_teams
        unit = idx // n_teams
        records.append(TrackingRecord(team, unit, 5, 10.0, 99))

    # 旧版晚到（revision=0 非法；revision=1 仅瞄准已被 rev2/rev3 覆盖的
    # 机组，才是确定的旧版，避免制造同版重复）
    upgraded = sorted(picked)
    for i in range(128):
        idx = upgraded[i % len(upgraded)]
        team = idx % n_teams
        unit = idx // n_teams
        records.append(TrackingRecord(team, unit, 1, 999.0, FAILED))
    # 显式非法修订版（rev=0）
    for i in range(64):
        idx = upgraded[(i + 128) % len(upgraded)]
        team = idx % n_teams
        unit = idx // n_teams
        records.append(TrackingRecord(team, unit, 0, 5.0, FAILED))

    return records


def shuffled_indices(n: int, rng: Lcg) -> array:
    """Fisher–Yates 生成随机下标排列（紧凑 64 位整数数组）。"""
    idx = array("q", range(n))
    for i in range(n - 1, 0, -1):
        j = rng.randrange(i + 1)
        idx[i], idx[j] = idx[j], idx[i]
    return idx


def batched(
    records: Sequence[TrackingRecord],
    order: Sequence[int],
    batch_sizes: Sequence[int],
) -> Iterator[List[TrackingRecord]]:
    """按给定下标顺序与分批大小产出记录批。"""
    pos = 0
    n = len(order)
    sizes = list(batch_sizes)
    while pos < n:
        size = sizes[pos % len(sizes)] if sizes else n
        chunk = [records[order[k]] for k in range(pos, min(pos + size, n))]
        pos += size
        yield chunk


def scale_records(records: Sequence[TrackingRecord], factor: float) -> List[TrackingRecord]:
    return [r.scaled(factor) for r in records]


def rss_mib() -> float:
    """当前进程常驻内存（MiB），优先读 /proc，其次 resource 模块。"""
    try:
        with open(f"/proc/{os.getpid()}/status", "r", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    kb = int(line.split()[1])
                    return kb / 1024.0
    except OSError:  # pragma: no cover - 非 Linux 兜底
        pass
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux 上 ru_maxrss 单位为 KiB
    return usage / 1024.0


class Timer:
    """秒表上下文。"""

    def __init__(self):
        self.elapsed = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.elapsed = time.perf_counter() - self._start
        return False


def pick_late_revision(rng: Lcg, n_teams: int = N_TEAMS, units_per_team: int = 2000) -> TrackingRecord:
    """随机挑一台机组生成一条更高修订版（用于 20 次单机晚到刷新）。"""
    team = rng.randrange(n_teams)
    unit = rng.randrange(units_per_team)
    grid = fixed_tick_grid(N_TICKS)
    duration = grid[rng.randrange(N_TICKS)]
    outcome = rng.randrange(3)
    return TrackingRecord(team, unit, 9, duration, outcome)
