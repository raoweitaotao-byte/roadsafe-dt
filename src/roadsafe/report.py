"""可视化与报告生成。

输出三张图：
    traffic.png    某一高风险时刻的路段俯视图（车辆按风险着色）
    risk.png       风险随时间的演化曲线
    roc.png         模型与规则基线的 ROC 曲线

同时生成 report.md / report.html，图片以 base64 内嵌，
整个 `runs/<name>/` 目录可以直接打包发给别人看。
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BG = "#0d1117"
FG = "#e6edf3"
ACCENT = "#4cc9f0"


def _style(ax) -> None:
    ax.set_facecolor("#161b22")
    for spine in ax.spines.values():
        spine.set_color("#30363d")
    ax.tick_params(colors=FG, labelsize=9)
    ax.xaxis.label.set_color(FG)
    ax.yaxis.label.set_color(FG)
    ax.title.set_color(FG)


def fig_traffic_snapshot(
    arr: np.ndarray, cols: List[str], out: Path, intersection_x: Optional[float] = None
) -> Path:
    ci = {c: i for i, c in enumerate(cols)}
    t = arr[:, ci["t"]]
    risk = arr[:, ci["risk"]]
    t_peak = float(t[int(np.argmax(risk))])
    sel = np.isclose(t, t_peak)
    x, y = arr[sel, ci["x"]], arr[sel, ci["y"]]
    r = arr[sel, ci["risk"]]
    vtype = arr[sel, ci["type"]]
    kind = arr[sel, ci["kind"]] if "kind" in ci else np.zeros(int(sel.sum()))
    is_ped = kind == 3

    fig, ax = plt.subplots(figsize=(13, 4.2), dpi=140)
    fig.patch.set_facecolor(BG)
    _style(ax)

    ax.axhspan(0.0, 7.0, color="#1f6feb", alpha=0.08)
    ax.axhspan(-7.0, 0.0, color="#f78166", alpha=0.08)
    for yv in (0.0, 3.5, -3.5):
        ax.axhline(yv, color="#30363d", lw=0.8, ls="--" if yv else "-")
    if intersection_x is not None:
        ax.axvspan(intersection_x - 12.0, intersection_x + 12.0,
                   color="#ffd166", alpha=0.10)
        ax.axvspan(intersection_x - 5.0, intersection_x + 5.0,
                   color="#ffd166", alpha=0.16)
        for xv in (intersection_x - 2.0, intersection_x + 2.0):
            ax.axvline(xv, color="#8b949e", lw=0.8, ls=":")
        ax.text(intersection_x, 10.2, "四相位信号交叉口", ha="center",
                color="#ffd166", fontsize=9)

    veh = ~is_ped
    sc = ax.scatter(x[veh], y[veh], c=r[veh], cmap="RdYlGn_r", vmin=0, vmax=1,
                    s=np.where(vtype[veh] == 1, 70, 26),
                    edgecolors="#0d1117", linewidths=0.4)
    if bool(is_ped.any()):
        ax.scatter(x[is_ped], y[is_ped], marker="x", c="#ffd166", s=28,
                   linewidths=1.4, label="行人")
        leg = ax.legend(facecolor="#161b22", edgecolor="#30363d", fontsize=8,
                        loc="upper right")
        for txt in leg.get_texts():
            txt.set_color(FG)
    ax.set_xlim(-20, max(float(x.max()) + 40, 1000))
    ax.set_ylim(-11, 11)
    ax.set_xlabel("沿路段距离 x / m")
    ax.set_ylabel("横向 y / m")
    ax.set_title(f"路网俯视图 · t = {t_peak:.1f} s · {int(veh.sum())} 辆在途")
    cb = fig.colorbar(sc, ax=ax, pad=0.01)
    cb.set_label("风险值", color=FG)
    cb.ax.tick_params(colors=FG)

    fig.tight_layout()
    fig.savefig(out, facecolor=BG)
    plt.close(fig)
    return out


def fig_risk_timeline(arr: np.ndarray, cols: List[str], out: Path) -> Path:
    ci = {c: i for i, c in enumerate(cols)}
    t = arr[:, ci["t"]]
    risk = arr[:, ci["risk"]]
    times = np.unique(t)
    rmax = np.array([risk[t == tt].max() if np.any(t == tt) else 0.0 for tt in times])
    rmean = np.array([risk[t == tt].mean() if np.any(t == tt) else 0.0 for tt in times])

    fig, ax = plt.subplots(figsize=(9, 3.4), dpi=140)
    fig.patch.set_facecolor(BG)
    _style(ax)
    ax.fill_between(times, 0, rmax, color="#ff5c7a", alpha=0.25, label="最大风险")
    ax.plot(times, rmax, color="#ff5c7a", lw=1.2)
    ax.plot(times, rmean, color=ACCENT, lw=1.6, label="平均风险")
    ax.set_xlabel("仿真时间 / s")
    ax.set_ylabel("风险值")
    ax.set_ylim(0, 1.02)
    ax.set_title("全网风险演化")
    leg = ax.legend(facecolor="#161b22", edgecolor="#30363d", fontsize=9)
    for txt in leg.get_texts():
        txt.set_color(FG)
    fig.tight_layout()
    fig.savefig(out, facecolor=BG)
    plt.close(fig)
    return out


def _roc(y: np.ndarray, score: np.ndarray) -> tuple:
    order = np.argsort(-score)
    y = y[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    tpr = tp / max(tp[-1], 1)
    fpr = fp / max(fp[-1], 1)
    return np.concatenate(([0.0], fpr)), np.concatenate(([0.0], tpr))


def fig_roc(y: np.ndarray, prob: np.ndarray, base: np.ndarray, auc_m: float, auc_b: float, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(4.8, 4.4), dpi=140)
    fig.patch.set_facecolor(BG)
    _style(ax)

    f, t = _roc(y, prob)
    ax.plot(f, t, color=ACCENT, lw=2, label=f"Transformer  AUC={auc_m:.3f}")
    f, t = _roc(y, base)
    ax.plot(f, t, color="#ffb86b", lw=1.6, ls="--", label=f"规则基线  AUC={auc_b:.3f}")
    ax.plot([0, 1], [0, 1], color="#484f58", lw=1, ls=":")

    ax.set_xlabel("假阳性率 FPR")
    ax.set_ylabel("真阳性率 TPR")
    ax.set_title("风险预警 ROC")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    leg = ax.legend(loc="lower right", facecolor="#161b22", edgecolor="#30363d", fontsize=8)
    for txt in leg.get_texts():
        txt.set_color(FG)
    fig.tight_layout()
    fig.savefig(out, facecolor=BG)
    plt.close(fig)
    return out


def _b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def build_report(run_dir: str | Path) -> Path:
    run = Path(run_dir)
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    eval_path = run / "eval.json"
    ev: Optional[Dict] = (
        json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else None
    )

    z = np.load(run / "trajectory.npz")
    arr, cols = z["data"], [str(c) for c in z["columns"]]

    figs = {
        "traffic": fig_traffic_snapshot(
            arr, cols, run / "traffic.png", metrics.get("intersection_x")
        ),
        "risk": fig_risk_timeline(arr, cols, run / "risk.png"),
    }
    roc_path = None
    if ev and "roc_y" in ev:
        roc_path = fig_roc(
            np.asarray(ev["roc_y"], dtype=float),
            np.asarray(ev["roc_prob"], dtype=float),
            np.asarray(ev["roc_base"], dtype=float),
            ev["model"]["auc"], ev["baseline_ttc"]["auc"],
            run / "roc.png",
        )
        figs["roc"] = roc_path

    md = _render_md(run, metrics, ev)
    (run / "report.md").write_text(md, encoding="utf-8")

    html = _render_html(run, metrics, ev, figs)
    out = run / "report.html"
    out.write_text(html, encoding="utf-8")
    return out


def _render_md(run: Path, m: Dict, ev: Optional[Dict]) -> str:
    lines = [
        "# RoadSafe-DT 仿真与风险评估报告",
        "",
        f"- 仿真时长：{m['duration_s']} s，积分步长 {m['dt_ms']} ms，共 {m['steps']} 步",
        f"- 路段：{m.get('road', '双向多车道路段')}",
        f"- 发车 {m['vehicles_spawned']} 辆，驶离 {m['vehicles_exited']} 辆，"
        f"平均车速 {m['avg_speed_kmh']} km/h，通行能力 {m['throughput_vph']} veh/h",
        f"- 冲突事件 {m['conflict_events']} 起（TTC < {m['ttc_threshold_s']} s），"
        f"几何最小净距 {m.get('min_clearance_m')} m，碰撞 {m['collisions']} 起",
        "",
    ]
    if ev:
        lines += [
            "## 风险预测",
            "",
            "| 指标 | Transformer | 规则基线（TTC） |",
            "| --- | --- | --- |",
            f"| AUC | {ev['model']['auc']} | {ev['baseline_ttc']['auc']} |",
            f"| 准确率 | {ev['model']['accuracy']} | {ev['baseline_ttc']['accuracy']} |",
            f"| 精确率 | {ev['model']['precision']} | {ev['baseline_ttc']['precision']} |",
            f"| 召回率 | {ev['model']['recall']} | {ev['baseline_ttc']['recall']} |",
            f"| F1 | {ev['model']['f1']} | {ev['baseline_ttc']['f1']} |",
            "",
            f"样本数 {ev['n_samples']}，正样本占比 {ev['positive_rate']:.2%}。",
            "",
        ]
    lines += [
        "## 图表",
        "",
        "![traffic](traffic.png)",
        "",
        "![risk](risk.png)",
        "",
    ]
    if "roc" in [p.name.split(".")[0] for p in run.glob("*.png")]:
        lines += ["![roc](roc.png)", ""]
    return "\n".join(lines)


def _render_html(run: Path, m: Dict, ev: Optional[Dict], figs: Dict[str, Path]) -> str:
    def img(key: str, alt: str) -> str:
        p = figs.get(key)
        if not p or not p.exists():
            return ""
        return f'<img alt="{alt}" src="data:image/png;base64,{_b64(p)}"/>'

    rows = ""
    if ev:
        rows = f"""
        <table>
          <tr><th>指标</th><th>Transformer</th><th>规则基线 (TTC)</th></tr>
          <tr><td>AUC</td><td>{ev['model']['auc']}</td><td>{ev['baseline_ttc']['auc']}</td></tr>
          <tr><td>准确率</td><td>{ev['model']['accuracy']}</td><td>{ev['baseline_ttc']['accuracy']}</td></tr>
          <tr><td>精确率</td><td>{ev['model']['precision']}</td><td>{ev['baseline_ttc']['precision']}</td></tr>
          <tr><td>召回率</td><td>{ev['model']['recall']}</td><td>{ev['baseline_ttc']['recall']}</td></tr>
          <tr><td>F1</td><td>{ev['model']['f1']}</td><td>{ev['baseline_ttc']['f1']}</td></tr>
        </table>"""

    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"/>
<title>RoadSafe-DT 报告</title>
<style>
:root {{ color-scheme: dark; }}
body {{ margin:0; padding:48px 24px; background:radial-gradient(1200px 600px at 20% -10%, #17324d 0%, #0d1117 55%);
        color:#e6edf3; font-family:-apple-system,"Segoe UI","Microsoft YaHei",sans-serif; }}
.wrap {{ max-width:1080px; margin:0 auto; }}
h1 {{ font-weight:600; letter-spacing:.5px; }}
.card {{ background:rgba(255,255,255,.05); border:1px solid rgba(255,255,255,.10);
         border-radius:16px; padding:20px 24px; margin:18px 0; backdrop-filter:blur(16px); }}
.kpi {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:14px; }}
.kpi div {{ background:rgba(255,255,255,.04); border-radius:12px; padding:14px 16px; }}
.kpi b {{ display:block; font-size:24px; color:#4cc9f0; margin-top:6px; }}
.kpi span {{ font-size:12px; color:#8b949e; }}
img {{ width:100%; border-radius:12px; margin-top:12px; }}
table {{ width:100%; border-collapse:collapse; font-size:14px; }}
th,td {{ padding:10px 12px; border-bottom:1px solid rgba(255,255,255,.08); text-align:left; }}
th {{ color:#8b949e; font-weight:500; }}
</style></head>
<body><div class="wrap">
<h1>RoadSafe-DT · 仿真与风险评估报告</h1>
<div class="card kpi">
  <div><span>仿真步长</span><b>{m['dt_ms']} ms</b></div>
  <div><span>平均车速</span><b>{m['avg_speed_kmh']} km/h</b></div>
  <div><span>通行能力</span><b>{m['throughput_vph']} veh/h</b></div>
  <div><span>冲突事件</span><b>{m['conflict_events']}</b></div>
  <div><span>几何最小净距</span><b>{m.get('min_clearance_m')} m</b></div>
</div>
<div class="card"><h2>路网俯视图</h2>{img('traffic', 'traffic')}</div>
<div class="card"><h2>风险演化</h2>{img('risk', 'risk')}</div>
<div class="card"><h2>风险预测评估</h2>{rows}{img('roc', 'roc')}</div>
</div></body></html>"""
