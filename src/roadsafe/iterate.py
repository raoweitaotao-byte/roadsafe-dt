"""累积迭代闭环：仿真 -> 存数据 -> 训练 -> 在新场景上测试 -> 再仿真。

每一轮的流程：

    第 i 轮
      ├─ 用新种子仿真（交通场景不同）
      ├─ 轨迹写入数据仓库（留存，不丢弃）
      ├─ 用仓库里**除本轮外**的全部历史数据训练
      ├─ 用**本轮**数据测试（严格留出，杜绝数据泄漏）
      └─ 记录 AUC / F1 并保存模型权重

这样做有三个好处：
    1. 数据量随轮次单调增长，模型不会因为一次仿真样本太少而欠拟合；
    2. 每轮测试集都是"没见过的新场景"，衡量的是**泛化**而非记忆；
    3. 全过程有 `history.json` 与曲线，可复现、可写进论文。
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .config import SimConfig
from .dataset import build_dataset
from .engine import COLUMNS, Simulation
from .evaluate import evaluate_all
from .store import DatasetStore, build_dataset_from_store
from .train import save_model, train_model

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BG, FG, ACCENT = "#0d1117", "#e6edf3", "#4cc9f0"


def run_loop(
    out_dir: str | Path,
    store_dir: str | Path,
    base_cfg: SimConfig,
    iterations: int = 4,
    epochs: int = 8,
    window: int = 32,
    horizon: int = 200,
    stride: int = 10,
    label_ttc: float = 3.0,
    neighbor_k: int = 4,
    verbose: bool = True,
) -> Dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    store = DatasetStore(store_dir)

    history: List[Dict] = []
    t_start = time.time()

    for it in range(1, iterations + 1):
        cfg = replace(base_cfg, seed=base_cfg.seed + it - 1)
        if verbose:
            print(f"\n[loop] ===== 第 {it}/{iterations} 轮  seed={cfg.seed} =====")

        # 1) 仿真
        sim = Simulation(cfg)
        res = sim.run()
        rec = store.add_run(
            res["trajectory"], COLUMNS,
            seed=cfg.seed, duration=cfg.duration, dt=cfg.dt,
            metrics=res["metrics"],
        )
        if verbose:
            print(f"[loop] 已留存 {rec.name}：冲突 {res['metrics']['conflict_events']} 起，"
                  f"最小净距 {res['metrics'].get('min_clearance_m')} m")

        entry = {
            "iteration": it,
            "seed": cfg.seed,
            "run": rec.name,
            "store_runs": len(store),
            "test_auc": None,
            "baseline_auc": None,
            "test_f1": None,
            "val_auc": None,
            "train_samples": 0,
            "test_samples": 0,
            "seconds": round(time.time() - t_start, 1),
        }

        # 2) 冷启动：第一轮只有数据，没有可训练的历史
        if len(store) < 2:
            if verbose:
                print("[loop] 冷启动：首轮数据已入库，等待下一轮训练")
            history.append(entry)
            continue

        # 3) 累积训练集 = 除本轮外的全部历史；测试集 = 本轮
        train_records = store.records[:-1]
        ds_train = build_dataset_from_store(
            store, train_records, window, horizon, stride, label_ttc,
            neighbor_k=neighbor_k,
        )
        ds_test = build_dataset(
            *store.load(rec), window=window, horizon=horizon,
            stride=stride, label_ttc=label_ttc, neighbor_k=neighbor_k,
        )

        if len(ds_train) < 100 or len(ds_test) < 30:
            if verbose:
                print(f"[loop] 样本不足（train={len(ds_train)}, test={len(ds_test)}），跳过训练")
            history.append(entry)
            continue

        model, hist = train_model(ds_train, epochs=epochs, seed=cfg.seed, verbose=verbose)
        ev = evaluate_all(model, ds_test)

        save_model(
            model, hist, out / f"model_it{it}.pt",
            extra={"iteration": it, "run": rec.name},
        )

        entry.update({
            "test_auc": ev["model"]["auc"],
            "baseline_auc": ev["baseline_ttc"]["auc"],
            "test_f1": ev["model"]["f1"],
            "val_auc": round(hist["best_val_auc"], 4),
            "train_samples": int(len(ds_train)),
            "test_samples": int(len(ds_test)),
            "seconds": round(time.time() - t_start, 1),
        })
        if verbose:
            print(f"[loop] 第 {it} 轮测试 AUC={entry['test_auc']} "
                  f"(基线 {entry['baseline_auc']})，训练样本 {len(ds_train)}")
        history.append(entry)

    # 4) 汇总
    result = {
        "iterations": iterations,
        "store": str(store.root),
        "store_runs": len(store),
        "total_seconds": round(time.time() - t_start, 1),
        "history": history,
    }
    (out / "history.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _plot_history(history, out / "iteration.png")
    (out / "loop_report.md").write_text(_render_md(result), encoding="utf-8")
    return result


def _plot_history(history: List[Dict], path: Path) -> Optional[Path]:
    pts = [h for h in history if h["test_auc"] is not None]
    if not pts:
        return None
    its = [h["iteration"] for h in pts]
    auc = [h["test_auc"] for h in pts]
    base = [h["baseline_auc"] for h in pts]

    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=140)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor("#161b22")
    for spine in ax.spines.values():
        spine.set_color("#30363d")
    ax.tick_params(colors=FG, labelsize=9)

    ax.plot(its, auc, marker="o", color=ACCENT, lw=2, label="Transformer（留出场景）")
    ax.plot(its, base, marker="s", color="#ffb86b", lw=1.4, ls="--", label="规则基线")
    ax.set_xlabel("迭代轮次", color=FG)
    ax.set_ylabel("AUC", color=FG)
    ax.set_title("累积数据迭代效果", color=FG)
    ax.set_ylim(0.45, 1.0)
    ax.grid(alpha=0.15)
    leg = ax.legend(facecolor="#161b22", edgecolor="#30363d", fontsize=9)
    for t in leg.get_texts():
        t.set_color(FG)
    fig.tight_layout()
    fig.savefig(path, facecolor=BG)
    plt.close(fig)
    return path


def _render_md(result: Dict) -> str:
    lines = [
        "# 累积迭代记录",
        "",
        f"- 数据仓库：`{result['store']}`，共 **{result['store_runs']}** 次仿真",
        f"- 总耗时：{result['total_seconds']} s",
        "",
        "| 轮次 | 种子 | 训练样本 | 测试样本 | 验证 AUC | 测试 AUC | 基线 AUC | F1 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for h in result["history"]:
        lines.append(
            f"| {h['iteration']} | {h['seed']} | {h['train_samples']} | {h['test_samples']} "
            f"| {h['val_auc'] if h['val_auc'] is not None else '-'} "
            f"| {h['test_auc'] if h['test_auc'] is not None else '-'} "
            f"| {h['baseline_auc'] if h['baseline_auc'] is not None else '-'} "
            f"| {h['test_f1'] if h['test_f1'] is not None else '-'} |"
        )
    lines += [
        "",
        "> 测试集永远来自当轮新仿真，未参与训练，因此上表的测试 AUC 反映的是**跨场景泛化**。",
        "",
        "![迭代曲线](iteration.png)",
        "",
    ]
    return "\n".join(lines)
