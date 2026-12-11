"""命令行入口：离线耐候评估、单机修订与备件调拨演示。

用法
----
全量演示（内置小样本，覆盖同刻既损又撤、整班早撤、晚到改判、调拨）::

    python -m wind_survival.cli demo

压测（185,000 台次 / 96 班组 / 1,920 刻度，输出计时与内存）::

    python -m wind_survival.cli perf
"""

from __future__ import annotations

import sys

from .model import FAILED, RUNNING, WITHDRAWN, TrackingRecord
from .evaluate import WeatherabilitySystem
from .allocation import (
    SparesDesk,
    AllocationRequest,
)
from .perf import (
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


def _print_header(title: str) -> None:
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def run_demo() -> None:
    _print_header("一、接收跟踪明细（含旧版晚到、非法记录与整班早撤）")
    system = WeatherabilitySystem()
    records = [
        # 班组甲：同刻既损又撤
        TrackingRecord("甲班", "1号机", 1, 100.0, FAILED),
        TrackingRecord("甲班", "2号机", 1, 100.0, WITHDRAWN),
        TrackingRecord("甲班", "3号机", 1, 200.0, RUNNING),
        # 甲班 2号机晚到新版：完好撤离 -> 真实损坏
        TrackingRecord("甲班", "2号机", 2, 100.0, FAILED),
        # 甲班 2号机旧版晚到（rev1），必须被拒
        TrackingRecord("甲班", "2号机", 1, 100.0, WITHDRAWN),
        # 班组乙：整班早撤（右删失），无真实损坏
        TrackingRecord("乙班", "4号机", 1, 80.0, WITHDRAWN),
        TrackingRecord("乙班", "5号机", 1, 120.0, WITHDRAWN),
        # 班组丙：全无有效机组 -> 不可评估
        TrackingRecord("丙班", "6号机", 1, -10.0, FAILED),
    ]
    system.ingest(records)
    for team in system.teams():
        store = system.store_of(team)
        print(
            f"  {team}: 有效机组 {len(store)} 台，拒收旧版 {store.rejected_legacy} 条，"
            f"拒收非法 {store.rejected_invalid} 条，可评估={store.is_evaluable()}"
        )

    _print_header("二、全量评估：在测数 n(t) 与存续比例 S(t)")
    system.set_fixed_grid([0.0, 100.0, 150.0, 200.0, 300.0])
    result = system.evaluate()
    for team in system.teams():
        curve = result.curve_of(team)
        if curve is None:
            print(f"  {team}: 不可评估（严禁借邻班充数）")
            continue
        n_at_risk, surv = curve
        print(f"  {team}:")
        for t, n, s in zip(result.ticks, n_at_risk, surv):
            print(f"    t={t:7.1f}  在测 n={n}  存续 S={s:.6f}")

    _print_header("三、确定性班组次序（平均存续升序，班组标识裁决并列）")
    for rank, (team, mean_s) in enumerate(result.ranking, 1):
        print(f"  {rank:2d}. {team}  平均存续={mean_s:.6f}")
    print(f"  不可评估班组（单列末尾）: {result.unevaluable}")

    _print_header("四、备件调拨：库存扣减、关窗阻拦、单侧改值与留档")
    desk = SparesDesk(system.survival_snapshot)
    desk.set_stock("西北区域仓", 6)
    desk.set_stock("西南区域仓", 1)
    desk.open_window("甲风场")
    desk.open_window("乙风场")
    system.attach_spares(desk)

    req_a = AllocationRequest(
        "REQ-A-001", "甲班", "西北区域仓", "甲风场",
        0.0, 200.0, quantity=2, survival_threshold=0.9,
    )
    order_a = desk.decide(req_a)
    print(f"  {order_a.request_id}: {order_a.status} —— {order_a.reason}")
    print(f"    预警: {order_a.warnings or '无'}")
    print(f"    西北区域仓实余: {desk.stock_of('西北区域仓')}")

    req_b = AllocationRequest(
        "REQ-B-001", "乙班", "西北区域仓", "乙风场",
        0.0, 200.0, quantity=1, survival_threshold=0.9,
    )
    order_b = desk.decide(req_b)
    print(f"  {order_b.request_id}: {order_b.status} —— {order_b.reason}")

    # 关窗阻拦
    desk.close_window("甲风场")
    req_c = AllocationRequest(
        "REQ-C-001", "甲班", "西北区域仓", "甲风场",
        0.0, 200.0, quantity=1, survival_threshold=0.9,
    )
    order_c = desk.decide(req_c)
    print(f"  {order_c.request_id}: {order_c.status} —— {order_c.reason}")

    # 库存扣空 -> 缺件队列
    req_d = AllocationRequest(
        "REQ-D-001", "甲班", "西南区域仓", "乙风场",
        0.0, 200.0, quantity=5, survival_threshold=0.9,
    )
    order_d = desk.decide(req_d)
    print(f"  {order_d.request_id}: {order_d.status} —— {order_d.reason}")

    _print_header("五、单机晚到改判联动（3号机改判真实损坏，重判甲班未决单）")
    report = system.apply_revision(TrackingRecord("甲班", "3号机", 2, 200.0, FAILED))
    print(f"  修订受理: {report['accepted']} —— {report['reason']}")
    print(f"  联动单据: {report['touched_orders']}")
    print(f"  REQ-C-001 当前: {order_c.status} —— {order_c.reason}")

    _print_header("六、留档翻查（版次 + 存续快照 + 状态流转）")
    for entry in desk.archive():
        snap = entry["snapshot"]
        print(
            f"  {entry['request_id']}: {entry['status']} | 版次 {entry['version']} | "
            f"最低存续 {snap['min_survival']:.6f} | 流转 {len(entry['history'])} 次"
        )


def run_perf() -> None:
    _print_header(
        f"压测：{N_RECORDS:,} 台次 / {N_TEAMS} 班组 / {N_TICKS} 刻度"
    )
    records = generate_records()
    ticks = list(fixed_tick_grid(N_TICKS))

    # 暖机（不计时）
    warm, _ = _build(records, ticks, seed=1)
    warm.evaluate()

    baseline = rss_mib()
    with Timer() as total:
        system, desk = _build(records, ticks, seed=2)
        with Timer() as eval_timer:
            system.evaluate()
        rng = Lcg(2027)
        with Timer() as alloc_timer:
            for round_id in range(3):
                for team in range(N_TEAMS):
                    req = AllocationRequest(
                        f"P{round_id}-{team}", team,
                        ("W1", "W2", "W3", "W4")[team % 4], team,
                        ticks[0], ticks[-1], 2, 0.98,
                    )
                    desk.decide(req)
    peak = rss_mib()

    refresh_rng = Lcg(77)
    times_ms = []
    for _ in range(20):
        rev = pick_late_revision(refresh_rng)
        with Timer() as t:
            system.apply_revision(rev)
        times_ms.append(t.elapsed * 1000.0)

    print(f"  暖机后全量评估 + 调拨三回 : {total.elapsed:6.3f} s   (预算 6 s)")
    print(f"    其中评估 {eval_timer.elapsed:.3f}s，调拨 {alloc_timer.elapsed:.3f}s")
    print(f"  20 次单机晚到刷新        : 平均 {sum(times_ms)/len(times_ms):5.2f} ms / "
          f"最慢 {max(times_ms):5.2f} ms   (预算 40 ms)")
    print(f"  常驻内存增幅             : {peak - baseline:6.2f} MiB "
          f"({baseline:.1f} -> {peak:.1f})   (红线 62 MiB)")
    reserved = sum(1 for a in desk.archive() if a["status"] == "预留")
    print(f"  调拨单留档               : {len(desk.archive())} 张（预留 {reserved} 张）")


def _build(records, ticks, seed):
    system = WeatherabilitySystem()
    system.set_fixed_grid(ticks)
    rng = Lcg(seed)
    order = shuffled_indices(len(records), rng)
    for chunk in batched(records, order, [1024, 4096, 8192, 1]):
        system.ingest(chunk)
    desk = SparesDesk(system.survival_snapshot)
    for wh in ("W1", "W2", "W3", "W4"):
        desk.set_stock(wh, 2000)
    for farm in range(N_TEAMS):
        desk.open_window(farm)
    system.attach_spares(desk)
    return system, desk


def main(argv=None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    command = argv[0] if argv else "demo"
    if command == "demo":
        run_demo()
        return 0
    if command == "perf":
        run_perf()
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
