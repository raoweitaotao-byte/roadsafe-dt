"""命令行入口。

典型用法：

    roadsafe all       --out runs/demo
    roadsafe simulate  --out runs/demo --duration 120 --dt 0.01
    roadsafe train     --run runs/demo --epochs 12
    roadsafe evaluate  --run runs/demo
    roadsafe report    --run runs/demo

未安装为命令时，等价于 `python -m roadsafe.cli ...`。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import SimConfig


def _cfg_from_args(args) -> SimConfig:
    cfg = SimConfig.load(args.config) if getattr(args, "config", None) else SimConfig()
    if getattr(args, "duration", None) is not None:
        cfg.duration = float(args.duration)
    if getattr(args, "dt", None) is not None:
        cfg.dt = float(args.dt)
    if getattr(args, "seed", None) is not None:
        cfg.seed = int(args.seed)
    cfg.validate()
    return cfg


def cmd_simulate(args) -> int:
    from .engine import Simulation

    cfg = _cfg_from_args(args)
    print(f"[simulate] {cfg.duration:.0f}s @ dt={cfg.dt*1000:.1f}ms  "
          f"({int(round(cfg.duration / cfg.dt))} 步)")
    sim = Simulation(cfg)
    res = sim.run(verbose=not args.quiet)
    out = sim.save(args.out)
    m = res["metrics"]
    print(f"[simulate] 完成 -> {out}")
    print(f"           平均车速 {m['avg_speed_kmh']} km/h | 通行能力 {m['throughput_vph']} veh/h")
    print(f"           冲突 {m['conflict_events']} 起 | 最小净距 {m.get('min_clearance_m')} m "
          f"| 碰撞 {m['collisions']} 起")
    return 0


def cmd_train(args) -> int:
    from .dataset import build_dataset, load_trajectory
    from .train import save_model, train_model

    run = Path(args.run)
    traj = run / "trajectory.npz"
    if not traj.exists():
        print(f"找不到 {traj}，请先运行 simulate", file=sys.stderr)
        return 2

    arr, cols = load_trajectory(traj)
    ds = build_dataset(
        arr, cols,
        window=args.window, horizon=args.horizon,
        stride=args.stride, label_ttc=args.label_ttc,
        neighbor_k=getattr(args, "neighbor_k", 4),
    )
    print(f"[train] 样本 {len(ds)} 条，正样本占比 {ds.positive_rate:.2%}，"
          f"窗口 {ds.window} 步")
    if len(ds) < 50:
        print("样本过少，请延长仿真时长或减小 stride", file=sys.stderr)
        return 2

    model, history = train_model(
        ds, epochs=args.epochs, seed=int(args.seed) if args.seed is not None else 0,
        verbose=True,
    )
    save_model(model, history, run / "model.pt")
    print(f"[train] best val AUC = {history['best_val_auc']:.4f}，"
          f"参数量 {history['num_parameters']}，耗时 {history['train_seconds']}s")
    return 0


def cmd_evaluate(args) -> int:
    from .dataset import build_dataset, load_trajectory
    from .evaluate import evaluate_all
    from .train import load_model

    run = Path(args.run)
    model_arg = getattr(args, "model", None)
    model_path = Path(model_arg) if model_arg else run / "model.pt"
    if not model_path.exists():
        print(f"找不到模型 {model_path}", file=sys.stderr)
        return 2

    arr, cols = load_trajectory(run / "trajectory.npz")
    ds = build_dataset(
        arr, cols, window=args.window, horizon=args.horizon,
        stride=args.stride, label_ttc=args.label_ttc,
        neighbor_k=getattr(args, "neighbor_k", 4),
    )
    model, blob = load_model(model_path)
    ev = evaluate_all(model, ds, threshold=args.threshold)

    # 为 ROC 图保存子采样后的曲线数据
    import numpy as np

    prob = ev.pop("prob")
    n = len(ds.y)
    idx = np.linspace(0, max(n - 1, 0), min(n, 3000)).astype(int) if n else np.array([], int)
    from .evaluate import baseline_scores, _minmax

    base = _minmax(baseline_scores(ds))
    out = {
        **ev,
        "roc_y": ds.y[idx].tolist(),
        "roc_prob": prob[idx].tolist(),
        "roc_base": base[idx].tolist(),
        "history": blob.get("history", {}),
    }
    (run / "eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    mm, bb = ev["model"], ev["baseline_ttc"]
    print(f"[eval] Transformer  AUC={mm['auc']}  F1={mm['f1']}  召回={mm['recall']}")
    print(f"[eval] 规则基线     AUC={bb['auc']}  F1={bb['f1']}  召回={bb['recall']}")
    return 0


def cmd_collect(args) -> int:
    """只跑一次仿真并存入数据仓库，不训练。"""
    from .engine import COLUMNS, Simulation
    from .store import DatasetStore

    cfg = _cfg_from_args(args)
    sim = Simulation(cfg)
    res = sim.run(verbose=not args.quiet)
    store = DatasetStore(args.store)
    rec = store.add_run(
        res["trajectory"], COLUMNS, cfg.seed, cfg.duration, cfg.dt, res["metrics"]
    )
    print(f"[collect] {rec.name} 已入库 -> {store.root}")
    print(f"          {store.summary()}")
    return 0


def cmd_loop(args) -> int:
    """累积迭代：仿真 -> 存数据 -> 训练 -> 新场景测试，循环若干轮。"""
    from .iterate import run_loop

    cfg = _cfg_from_args(args)
    res = run_loop(
        out_dir=args.out,
        store_dir=args.store,
        base_cfg=cfg,
        iterations=args.iterations,
        epochs=args.epochs,
        window=args.window,
        horizon=args.horizon,
        stride=args.stride,
        label_ttc=args.label_ttc,
        neighbor_k=getattr(args, "neighbor_k", 4),
        verbose=not args.quiet,
    )
    print(f"\n[loop] 完成：{res['store_runs']} 次仿真入库，"
          f"耗时 {res['total_seconds']}s -> {args.out}")
    for h in res["history"]:
        if h["test_auc"] is not None:
            print(f"        轮次 {h['iteration']}: 测试 AUC={h['test_auc']} "
                  f"(基线 {h['baseline_auc']}, 训练样本 {h['train_samples']})")
    return 0


def cmd_calibrate(args) -> int:
    """用仿真或真实轨迹标定 IDM 参数；无数据时跑合成自检。"""
    from .calibration import (
        calibrate_idm,
        observations_from_trajectory,
        synthetic_self_test,
    )

    if not args.run and not args.data:
        res = synthetic_self_test()
        print("[calibrate] 无输入数据，执行合成自检（已知参数可复原）")
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    import numpy as np

    if args.data:
        p = Path(args.data)
        if p.suffix.lower() == ".npz":
            z = np.load(p)
            arr, cols = z["data"], [str(c) for c in z["columns"]]
        else:
            from .io_ngsim import load_real_trajectory, to_trajectory, validate
            obs = load_real_trajectory(p)
            print(f"[calibrate] 真实数据校验：{validate(obs)}")
            arr, cols = to_trajectory(obs)
    else:
        from .dataset import load_trajectory
        arr, cols = load_trajectory(Path(args.run) / "trajectory.npz")

    data = observations_from_trajectory(arr, cols)
    res = calibrate_idm(data)
    print(f"[calibrate] 有效样本 {res['n']}，"
          f"RMSE {res['initial_rmse']} -> {res['rmse']}")
    print("[calibrate] 标定参数：" + json.dumps(res["params"], ensure_ascii=False))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"[calibrate] -> {args.out}")
    return 0


def cmd_fetch_data(args) -> int:
    """下载公开真实轨迹；无网络时回退到合成参考数据。"""
    from .fetch_real_data import fetch

    res = fetch(args.out, url=args.url, timeout=args.timeout, seed=args.seed)
    print(f"[fetch-data] 来源 {res['source']} -> {res['path']}")
    print(f"             行数 {res['rows']}，车辆 {res['vehicles']}；{res['note']}")
    return 0


def cmd_report(args) -> int:
    from .report import build_report

    out = build_report(args.run)
    print(f"[report] -> {out}")
    return 0


def cmd_all(args) -> int:
    rc = cmd_simulate(args)
    if rc:
        return rc
    args.run = args.out
    rc = cmd_train(args)
    if rc:
        return rc
    rc = cmd_evaluate(args)
    if rc:
        return rc
    return cmd_report(args)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="roadsafe",
        description="RoadSafe-DT：高精度微观交通仿真与道路安全风险评价",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_common(sp):
        sp.add_argument("--config", type=str, default=None, help="JSON 配置文件路径")
        sp.add_argument("--duration", type=float, default=None, help="仿真时长（秒）")
        sp.add_argument("--dt", type=float, default=None, help="积分步长（秒），0.001 即 1 ms")
        sp.add_argument("--seed", type=int, default=None)

    def add_dataset(sp):
        sp.add_argument("--window", type=int, default=32)
        sp.add_argument("--horizon", type=int, default=200)
        sp.add_argument("--stride", type=int, default=10)
        sp.add_argument("--label-ttc", dest="label_ttc", type=float, default=3.0,
                        help="未来多少秒内出现 TTC 低于该值即视为正样本")
        sp.add_argument("--neighbor-k", dest="neighbor_k", type=int, default=4,
                        help="交互图：每辆车取最近 K 个同向邻居，0 表示关闭")

    sp = sub.add_parser("simulate", help="运行微观交通仿真")
    add_common(sp)
    sp.add_argument("--out", required=True)
    sp.add_argument("--quiet", action="store_true")
    sp.set_defaults(func=cmd_simulate)

    sp = sub.add_parser("train", help="训练 Transformer 风险预测模型")
    sp.add_argument("--run", required=True)
    sp.add_argument("--epochs", type=int, default=12)
    sp.add_argument("--seed", type=int, default=0)
    add_dataset(sp)
    sp.set_defaults(func=cmd_train)

    sp = sub.add_parser("evaluate", help="评估模型并与规则基线对比")
    sp.add_argument("--run", required=True)
    sp.add_argument("--model", default=None)
    sp.add_argument("--threshold", type=float, default=0.5)
    add_dataset(sp)
    sp.set_defaults(func=cmd_evaluate)

    sp = sub.add_parser("collect", help="运行一次仿真并存入数据仓库")
    add_common(sp)
    sp.add_argument("--store", default="data/store")
    sp.add_argument("--quiet", action="store_true")
    sp.set_defaults(func=cmd_collect)

    sp = sub.add_parser("loop", help="累积迭代：仿真入库 -> 训练 -> 新场景测试，循环多轮")
    add_common(sp)
    sp.add_argument("--out", required=True)
    sp.add_argument("--store", default="data/store")
    sp.add_argument("--iterations", type=int, default=4)
    sp.add_argument("--epochs", type=int, default=8)
    sp.add_argument("--quiet", action="store_true")
    add_dataset(sp)
    sp.set_defaults(func=cmd_loop)

    sp = sub.add_parser("report", help="生成可视化报告")
    sp.add_argument("--run", required=True)
    sp.set_defaults(func=cmd_report)

    sp = sub.add_parser("fetch-data", help="下载真实轨迹；离线时生成合成参考数据")
    sp.add_argument("--out", default="data/reference.npz",
                    help="输出 npz 路径（data + columns + source）")
    sp.add_argument("--url", default=None, help="公开轨迹 CSV 下载地址（NGSIM/HighD）")
    sp.add_argument("--timeout", type=float, default=20.0)
    sp.add_argument("--seed", type=int, default=7)
    sp.set_defaults(func=cmd_fetch_data)

    sp = sub.add_parser("calibrate", help="标定 IDM 参数（轨迹或真实数据）")
    sp.add_argument("--run", default=None, help="仿真产物目录（读取 trajectory.npz）")
    sp.add_argument("--data", default=None, help="真实轨迹 CSV（NGSIM/HighD）或 npz")
    sp.add_argument("--out", default=None, help="标定结果 JSON 输出路径")
    sp.set_defaults(func=cmd_calibrate)

    sp = sub.add_parser("all", help="一键执行 simulate -> train -> evaluate -> report")
    add_common(sp)
    sp.add_argument("--out", required=True)
    sp.add_argument("--epochs", type=int, default=12)
    sp.add_argument("--quiet", action="store_true")
    sp.add_argument("--threshold", type=float, default=0.5)
    add_dataset(sp)
    sp.set_defaults(func=cmd_all)

    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
