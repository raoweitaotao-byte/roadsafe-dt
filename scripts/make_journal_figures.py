"""Generate journal-style (Nature-Energy-like) multi-panel figures.

All quantitative panels are computed from the simulation artefacts in
``runs/v03`` and ``runs/loop_v03_final2``.  The underlying trajectories are
**synthetic simulation output**, not field measurements; captions state this
explicitly.

Outputs
-------
docs/figures/fig1.png / fig1.pdf   flagship 9-panel system figure
docs/figures/fig2.png / fig2.pdf   validation & robustness figure

Run from the repository root::

    python scripts/make_journal_figures.py
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle

try:  # optional, used only for smoothing measured lateral acceleration
    from scipy.signal import savgol_filter
    from scipy.optimize import curve_fit

    HAVE_SCIPY = True
except Exception:  # pragma: no cover
    HAVE_SCIPY = False

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / "v03"
LOOP = ROOT / "runs" / "loop_v03_final2"
OUT = ROOT / "docs" / "figures"

# ----------------------------------------------------------------------------
# global style
# ----------------------------------------------------------------------------
BLUE = "#2F5D9E"
RED = "#BF3B3B"
AMBER = "#E0A33A"
GREEN = "#4F8F6B"
PURPLE = "#7C6BA8"
SLATE = "#4A5560"
GREY = "#9AA3AC"
LIGHT = "#DDE3EA"

TYPE_COLOR = {0: BLUE, 1: AMBER, 2: GREEN, 3: RED}
TYPE_NAME = {0: "Car", 1: "Truck", 2: "E-bike", 3: "Pedestrian"}
TYPE_SIZE = {0: (4.6, 1.9), 1: (7.6, 2.4), 2: (1.8, 0.7), 3: (0.6, 0.6)}

# signal programme (mirrors runs/v03/config.json -> SignalController)
SIG = dict(green=22.0, yellow=3.0, all_red=2.0, left=8.0, left_yellow=3.0,
           ns=10.0, ns_yellow=3.0, walk=12.0, flash=3.0)
PHASES = [
    ("ew", "green", SIG["green"]), ("ew", "yellow", SIG["yellow"]),
    ("allred", "red", SIG["all_red"]),
    ("left", "green", SIG["left"]), ("left", "yellow", SIG["left_yellow"]),
    ("allred", "red", SIG["all_red"]),
    ("ns", "green", SIG["ns"]), ("ns", "yellow", SIG["ns_yellow"]),
    ("allred", "red", SIG["all_red"]),
    ("ped", "walk", SIG["walk"]), ("ped", "flash", SIG["flash"]),
]
CYCLE = sum(d for _, _, d in PHASES)


def _phase_at(t: float):
    local = t % CYCLE
    acc = 0.0
    for name, state, dur in PHASES:
        if local < acc + dur:
            return name, state
        acc += dur
    return "ew", "green"


def ew_state(t: float) -> str:
    name, state = _phase_at(t)
    return state if name == "ew" else "red"


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 6.4,
        "axes.labelsize": 6.4,
        "axes.titlesize": 6.8,
        "xtick.labelsize": 5.6,
        "ytick.labelsize": 5.6,
        "legend.fontsize": 5.4,
        "axes.linewidth": 0.5,
        "axes.edgecolor": "#222222",
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.minor.width": 0.35,
        "ytick.minor.width": 0.35,
        "xtick.minor.size": 1.4,
        "ytick.minor.size": 1.4,
        "xtick.top": True,
        "ytick.right": True,
        "legend.frameon": False,
        "lines.linewidth": 0.9,
        "lines.solid_capstyle": "round",
        "savefig.dpi": 600,
        "figure.dpi": 120,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def panel_label(ax, letter: str, dx: float = -0.15, dy: float = 1.07) -> None:
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=8.2,
            fontweight="bold", va="bottom", ha="left", color="#111111")


def tidy(ax) -> None:
    ax.tick_params(which="both", color="#333333")
    for s in ax.spines.values():
        s.set_linewidth(0.5)


# ----------------------------------------------------------------------------
# data loading
# ----------------------------------------------------------------------------
def load_traj(path: Path):
    z = np.load(path)
    data = z["data"]
    cols = [str(c) for c in z["columns"]]
    return {c: data[:, i] for i, c in enumerate(cols)}


def load_eval():
    with open(RUN / "eval.json", encoding="utf-8") as fh:
        return json.load(fh)


def load_metrics():
    with open(RUN / "metrics.json", encoding="utf-8") as fh:
        return json.load(fh)


def load_conflicts():
    with open(RUN / "conflicts.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return {k: np.array([float(r[k]) for r in rows]) for k in
            ("time", "vid", "leader_vid", "lane", "ttc", "gap", "drac", "risk")}


def rolling_mean(x: np.ndarray, w: int) -> np.ndarray:
    if w <= 1:
        return x
    k = np.ones(w) / w
    pad = np.pad(x, (w // 2, w - 1 - w // 2), mode="edge")
    return np.convolve(pad, k, mode="valid")


# ----------------------------------------------------------------------------
# Fig. 1 panel a -- corridor schematic
# ----------------------------------------------------------------------------
def panel_scenario(ax, d, metrics) -> None:
    ax.set_xlim(-25, 1025)
    ax.set_ylim(-17.0, 20.0)
    ax.set_xticks([0, 200, 400, 600, 800, 1000])
    ax.set_yticks([-7, -3.5, 0, 3.5, 7])
    ax.set_yticklabels(["", "", "", "", ""])
    ax.set_xlabel("Longitudinal position x (m)")
    ax.set_ylabel("Cross-section y (m)")
    tidy(ax)

    # carriageways
    ax.add_patch(Rectangle((0, 0), 1000, 7, facecolor=BLUE, alpha=0.055, lw=0))
    ax.add_patch(Rectangle((0, -7), 1000, 7, facecolor=RED, alpha=0.055, lw=0))
    for y in (-7, -3.5, 0, 3.5, 7):
        ax.plot([0, 1000], [y, y], color="#444444", lw=0.45,
                ls="-" if y else "--")

    # intersection / cross street
    ax.add_patch(Rectangle((292, -17), 16, 34, facecolor="#E8EBEF",
                           edgecolor="none", zorder=0))
    for xv in (292, 308):
        ax.plot([xv, xv], [-17, 17], color="#777777", lw=0.45, ls=":")
    # crosswalk (zebra)
    for yy in np.arange(-6.6, 7.0, 0.9):
        ax.add_patch(Rectangle((297.2, yy), 5.6, 0.45, facecolor="#333333",
                               alpha=0.55, lw=0))
    # stop lines
    ax.plot([295, 295], [0.2, 7], color="#111111", lw=0.9)
    ax.plot([305, 305], [-7, -0.2], color="#111111", lw=0.9)
    # left-turn arc
    th = np.linspace(-np.pi / 2, 0, 60)
    ax.plot(295 + 7 * np.cos(th), 5.25 + 7 + 7 * np.sin(th),
            color=PURPLE, lw=0.8, ls="--")

    # work zone in outer eastbound lane
    ax.add_patch(Rectangle((520, 3.5), 180, 3.5, facecolor=AMBER, alpha=0.18,
                           edgecolor=AMBER, lw=0.5, hatch="////"))
    xc = np.arange(524, 700, 16)
    ax.plot(xc, np.full_like(xc, 3.9), marker="^", color=AMBER, ms=2.4,
            ls="none")

    # snapshot of the network state (pedestrian-walk phase, 8 pedestrians)
    t_grid = np.unique(d["t"])
    t_snap = float(t_grid[np.argmin(np.abs(t_grid - 133.4))])
    m = np.isclose(d["t"], t_snap)
    xs, ys = d["x"][m], d["y"][m]
    kinds = d["kind"][m].astype(int)
    risks = d["risk"][m]
    headings = d["heading"][m]

    for x0, y0, k, risk, hd in zip(xs, ys, kinds, risks, headings):
        if k == 3:
            ax.plot(x0, y0, marker="o", ms=2.4, mfc=RED, mec="white",
                    mew=0.35, zorder=6)
            continue
        L, W = TYPE_SIZE[k]
        L, W = L * 1.7, W * 1.7  # visual magnification for legibility
        c, s = math.cos(hd), math.sin(hd)
        corners = np.array([[-L / 2, -W / 2], [L / 2, -W / 2],
                            [L / 2, W / 2], [-L / 2, W / 2]])
        rot = np.array([[c, -s], [s, c]])
        pts = corners @ rot.T + np.array([x0, y0])
        ax.add_patch(Polygon(pts, closed=True, facecolor=TYPE_COLOR[k],
                             edgecolor="#8B1A1A" if risk > 0.30 else "white",
                             lw=0.45 if risk > 0.30 else 0.25, alpha=0.95,
                             zorder=5))

    # annotations
    ax.annotate("Four-phase signalised\nintersection + crosswalk",
                xy=(304, 7.3), xytext=(360, 15.2), fontsize=5.3,
                ha="left", va="center", color="#333333",
                arrowprops=dict(arrowstyle="-", lw=0.5, color="#555555"))
    ax.annotate("Work zone\n(lane closure)", xy=(610, 7.2), xytext=(640, 14.4),
                fontsize=5.3, ha="left", va="center", color="#333333",
                arrowprops=dict(arrowstyle="-", lw=0.5, color="#555555"))
    ax.annotate("Left-turn arc", xy=(296.5, 11.8), xytext=(120, 16.4),
                fontsize=5.3, ha="left", va="center", color=PURPLE,
                arrowprops=dict(arrowstyle="-", lw=0.5, color=PURPLE))
    ax.text(40, 8.6, "Eastbound (2 lanes)", fontsize=5.3, color=BLUE)
    ax.text(40, -9.6, "Westbound (2 lanes)", fontsize=5.3, color=RED)

    # scale bar + north arrow
    ax.plot([30, 130], [-14.0, -14.0], color="#111111", lw=1.4,
            solid_capstyle="butt")
    ax.text(80, -15.6, "100 m", ha="center", fontsize=5.0)
    ax.annotate("", xy=(985, 12.0), xytext=(985, 6.0),
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color="#111111"))
    ax.text(985, 12.6, "N", ha="center", fontsize=5.4)

    handles = [Rectangle((0, 0), 1, 1, fc=TYPE_COLOR[k], ec="none", label=TYPE_NAME[k])
               for k in range(4)]
    ax.legend(handles=handles, loc="lower center", ncol=4, handlelength=0.9,
              handletextpad=0.35, columnspacing=1.0, borderaxespad=0.2,
              bbox_to_anchor=(0.52, -0.02))
    ax.set_title(f"Synthetic digital-twin corridor  ·  t = {t_snap:.1f} s  ·  "
                 f"{int((kinds < 3).sum())} vehicles, {int((kinds == 3).sum())} pedestrians",
                 fontsize=6.4, pad=3)


# ----------------------------------------------------------------------------
# Fig. 1 panel b -- lane-change kinematics (quintic validation)
# ----------------------------------------------------------------------------
def _find_lane_change(d):
    vid = d["vid"].astype(int)
    lane = d["lane"].astype(int)
    t = d["t"]
    best = None
    for v in np.unique(vid):
        idx = np.where(vid == v)[0]
        idx = idx[np.argsort(t[idx])]
        ls = lane[idx]
        for k in range(1, len(idx)):
            if 0 <= ls[k - 1] <= 1 and 0 <= ls[k] <= 1 and ls[k] != ls[k - 1]:
                span = t[idx[-1]] - t[idx[k]]
                if best is None or abs(ls[k] - ls[k - 1]) > 0:
                    # prefer the event with the longest observable window
                    if best is None or span > best[3]:
                        best = (v, t[idx[k]], ls[k - 1], span, idx[k])
    return best


def panel_lane_change(fig, gs_cell, d) -> None:
    ev = _find_lane_change(d)
    t = d["t"]
    vid = d["vid"].astype(int)
    if ev is None:
        ax = fig.add_subplot(gs_cell)
        ax.text(0.5, 0.5, "no lane change recorded", ha="center")
        panel_label(ax, "b")
        return
    v, t0, l0, _span, _k = ev
    m = (vid == v) & (t >= t0 - 1.0) & (t <= t0 + 9.0)
    tt = t[m]
    o = np.argsort(tt)
    tt, yy = tt[o], d["y"][m][o]
    hd = np.degrees(d["heading"][m][o])

    y_start = 1.75 if l0 == 0 else 5.25
    y_end = 5.25 if l0 == 0 else 1.75
    D = y_end - y_start
    rel = tt - t0

    def quintic_y(dur):
        p = np.clip(rel / dur, 0.0, 1.0)
        f = 1 - 10 * p ** 3 + 15 * p ** 4 - 6 * p ** 5
        return y_end + (y_start - y_end) * f

    # least-squares duration of the prescribed quintic
    fitm = (rel >= 0) & (rel <= 8)
    grid = np.arange(2.0, 8.01, 0.02)
    sse = [np.sum((quintic_y(T)[fitm] - yy[fitm]) ** 2) for T in grid]
    T = float(grid[int(np.argmin(sse))])
    p = np.clip(rel / T, 0.0, 1.0)
    f = 1 - 10 * p ** 3 + 15 * p ** 4 - 6 * p ** 5
    y_ref = y_end + (y_start - y_end) * f
    gp = 30 * p ** 2 - 60 * p ** 3 + 30 * p ** 4
    gpp = -60 * p + 180 * p ** 2 - 120 * p ** 3
    gppp = 60 - 360 * p + 360 * p ** 2
    a_ref = D * gpp / T ** 2
    j_ref = D * gppp / T ** 3

    sub = gs_cell.subgridspec(3, 1, height_ratios=[1.0, 1.0, 0.8], hspace=0.12)
    ax1 = fig.add_subplot(sub[0])
    ax2 = fig.add_subplot(sub[1], sharex=ax1)
    ax3 = fig.add_subplot(sub[2], sharex=ax1)

    sel = rel <= T + 0.6
    ax1.plot(rel[sel], yy[sel], color="#111111", lw=0.9, marker="o", ms=1.1,
             label="Recorded")
    ax1.plot(rel[sel], y_ref[sel], color=BLUE, lw=1.1, ls="-", label="Quintic plan")
    ax1.set_ylabel("y (m)")
    ax1.legend(loc="lower right", handlelength=1.2, borderaxespad=0.3)
    ax1.set_yticks([1.75, 5.25])
    ax1.set_yticklabels(["1.75", "5.25"])

    if HAVE_SCIPY and sel.sum() > 12:
        a_meas = savgol_filter(yy[sel], 11, 2, deriv=2, delta=0.1)
    else:
        a_meas = np.gradient(np.gradient(yy[sel], 0.1), 0.1)
    ax2.axhspan(-1.5, 1.5, color=GREEN, alpha=0.10, lw=0)
    ax2.plot([0, T], [1.5, 1.5], color=GREEN, lw=0.5, ls="--")
    ax2.plot([0, T], [-1.5, -1.5], color=GREEN, lw=0.5, ls="--")
    ax2.plot(rel[sel], a_meas, color="#111111", lw=0.8)
    ax2.plot(rel[sel], a_ref[sel], color=BLUE, lw=1.0)
    ax2.set_ylabel("a$_y$\n(m s$^{-2}$)")
    ax2.set_ylim(-1.9, 1.9)
    ax2.text(T * 0.98, 1.58, "limit ±1.5", color=GREEN, fontsize=4.9,
             ha="right", va="bottom")

    if HAVE_SCIPY and sel.sum() > 24:
        j_meas = savgol_filter(yy[sel], 21, 2, deriv=3, delta=0.1)
    else:
        j_meas = np.zeros(sel.sum())
    ax3.axhspan(-1.5, 1.5, color=GREEN, alpha=0.10, lw=0)
    ax3.plot([0, T], [1.5, 1.5], color=GREEN, lw=0.5, ls="--")
    ax3.plot([0, T], [-1.5, -1.5], color=GREEN, lw=0.5, ls="--")
    ax3.plot(rel[sel], j_meas, color="#555555", lw=0.7, alpha=0.5)
    ax3.plot(rel[sel], j_ref[sel], color=BLUE, lw=1.0)
    ax3.set_ylabel("Jerk\n(m s$^{-3}$)")
    ax3.set_xlabel("Time from lane-change start (s)")
    ax3.set_ylim(-2.7, 2.7)
    ax3.text(T * 0.98, 2.05, "jerk bound sets T", color=GREEN, fontsize=4.8,
             ha="right", va="bottom")

    for a in (ax1, ax2):
        a.tick_params(labelbottom=False)
    for a in (ax1, ax2, ax3):
        tidy(a)
        a.axvline(T, color=PURPLE, lw=0.6, ls=":")
    panel_label(ax1, "b", dx=-0.22, dy=1.12)
    ax1.set_title(f"Lane change (veh {v}; D = {abs(D):.1f} m, T = {T:.1f} s)",
                  fontsize=5.9, pad=3)


# ----------------------------------------------------------------------------
# Fig. 1 panel c -- network time series
# ----------------------------------------------------------------------------
def panel_timeseries(ax, d, con) -> None:
    t = d["t"]
    speed = d["v"]
    kind = d["kind"]
    tgrid = np.arange(1.0, 150.0, 1.0)
    mean_v, p10, p90, flow = [], [], [], []
    for tc in tgrid:
        m = np.isclose(t, tc, atol=0.051) & (kind < 3)
        vv = speed[m] * 3.6
        mean_v.append(np.mean(vv) if vv.size else np.nan)
        p10.append(np.percentile(vv, 10) if vv.size else np.nan)
        p90.append(np.percentile(vv, 90) if vv.size else np.nan)
        flow.append(vv.size)
    mean_v, p10, p90 = map(np.array, (mean_v, p10, p90))
    flow = np.array(flow) * 3600.0  # instantaneous count -> veh/h

    for t0, t1 in _phase_intervals(150.0 + CYCLE):
        st = ew_state((t0 + t1) / 2)
        color = {"green": GREEN, "yellow": AMBER}.get(st, "#D66A6A")
        ax.axvspan(t0, t1, color=color, alpha=0.09, lw=0)

    ax.fill_between(tgrid, p10, p90, color=BLUE, alpha=0.16, lw=0,
                    label="P10–P90")
    ax.plot(tgrid, mean_v, color=BLUE, lw=0.9, label="Mean speed")
    ax.set_xlim(0, 150)
    ax.set_ylim(0, 60)
    ax.set_xlabel("Simulation time (s)")
    ax.set_ylabel("Speed (km h$^{-1}$)", color=BLUE)
    ax.tick_params(axis="y", colors=BLUE)

    ax2 = ax.twinx()
    bins = np.arange(0, 151, 5)
    cnt, _ = np.histogram(con["time"], bins=bins)
    ax2.bar(bins[:-1] + 2.5, cnt, width=4.2, color=RED, alpha=0.45, lw=0,
            label="Conflicts (5 s)")
    ax2.set_ylabel("Conflict events / 5 s", color=RED)
    ax2.tick_params(axis="y", colors=RED)
    ax2.set_ylim(0, max(cnt.max() * 1.8, 4))

    ax.plot(tgrid, flow / 3600.0 * 0 + np.nan, color="none")
    ax.set_title("Network dynamics under signal control", fontsize=6.4, pad=3)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", ncol=1,
              handlelength=1.4, borderaxespad=0.2)
    tidy(ax)
    tidy(ax2)
    # signal ribbon
    ax.text(1, 58.2, "EW through:", fontsize=4.9, va="top")
    ax.text(42, 58.2, "green", fontsize=4.9, color=GREEN, va="top")
    ax.text(60, 58.2, "yellow", fontsize=4.9, color=AMBER, va="top")
    ax.text(73, 58.2, "red", fontsize=4.9, color="#B05050", va="top")
    panel_label(ax, "c")


def _phase_intervals(tmax: float):
    out = []
    t = 0.0
    while t < tmax:
        name, state, dur = PHASES[0]
        for name, state, dur in PHASES:
            out.append((t, t + dur))
            t += dur
            if t >= tmax:
                break
    return out


# ----------------------------------------------------------------------------
# Fig. 1 panel d -- space-time diagram
# ----------------------------------------------------------------------------
def panel_spacetime(ax, d) -> None:
    t = d["t"]
    lane = d["lane"]
    x = d["x"]
    v = d["v"] * 3.6
    kind = d["kind"]
    xb = np.arange(0, 1002, 10)
    tb = np.arange(0, 150.5, 0.5)
    grid = np.full((len(tb) - 1, len(xb) - 1), np.nan)
    m = np.isin(lane, (0, 1)) & (kind < 3)
    ii = np.digitize(t[m], tb) - 1
    jj = np.digitize(x[m], xb) - 1
    ok = (ii >= 0) & (ii < grid.shape[0]) & (jj >= 0) & (jj < grid.shape[1])
    ii, jj, vv = ii[ok], jj[ok], v[m][ok]
    order = np.lexsort((vv, jj, ii))
    ii, jj, vv = ii[order], jj[order], vv[order]
    key = ii * grid.shape[1] + jj
    uniq, start = np.unique(key, return_index=True)
    sums = np.add.reduceat(vv, start)
    counts = np.diff(np.append(start, len(vv)))
    grid.ravel()[uniq] = sums / counts

    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad("#EDEFF2")
    im = ax.imshow(grid.T, origin="lower", aspect="auto",
                   extent=[0, 150, 0, 1000], cmap=cmap, vmin=0, vmax=55,
                   interpolation="nearest")
    for t0, t1 in _phase_intervals(152):
        st = ew_state((t0 + t1) / 2)
        if st == "red":
            ax.axvspan(t0, t1, color="#C0392B", alpha=0.10, lw=0)
    ax.axvline(520, color="white", lw=0.5, ls="--")
    ax.axvline(700, color="white", lw=0.5, ls="--")
    ax.text(610, 1015, "Work zone", color="white", fontsize=5.2, ha="center")
    ax.text(300, 1015, "Intersection", color="white", fontsize=5.2, ha="center")
    ax.set_xlabel("Simulation time (s)")
    ax.set_ylabel("Position x (m)")
    ax.set_title("Space–time speed field (eastbound lanes)", fontsize=6.4, pad=3)
    cb = ax.inset_axes([0.56, 0.055, 0.38, 0.030])
    cbar = plt.colorbar(im, cax=cb, orientation="horizontal")
    cbar.ax.set_title("Speed (km h$^{-1}$)", fontsize=4.5, pad=1.5)
    cbar.ax.tick_params(labelsize=4.4, length=1.3, width=0.4, pad=1)
    cbar.outline.set_linewidth(0.4)
    tidy(ax)
    panel_label(ax, "d")


# ----------------------------------------------------------------------------
# Fig. 1 panel e -- interaction snapshot
# ----------------------------------------------------------------------------
def panel_interaction(ax, d, metrics) -> None:
    t = d["t"]
    risk = d["risk"]
    i_peak = int(np.argmax(risk))
    t_star = float(t[i_peak])
    m = np.isclose(t, t_star)
    idx = np.where(m)[0]
    ego_i = idx[int(np.argmax(risk[idx]))]
    ego = {k: float(d[k][ego_i]) for k in ("x", "y", "heading", "v", "risk")}

    def to_ego(xs, ys, hd):
        dx, dy = xs - ego["x"], ys - ego["y"]
        c, s = math.cos(-ego["heading"]), math.sin(-ego["heading"])
        return dx * c - dy * s, dx * s + dy * c

    kinds_all = d["kind"][m].astype(int)
    xs, ys = d["x"][m], d["y"][m]
    hds = d["heading"][m]
    rk = risk[m]
    vv = d["v"][m]
    ex, ey = to_ego(xs, ys, hds)

    for r in (10, 25, 50):
        ax.add_patch(plt.Circle((0, 0), r, fill=False, ls=":", lw=0.45,
                                color=GREY, zorder=1))
        ax.text(r * 0.72, -r * 0.72, f"{r} m", fontsize=4.4, color=GREY)

    # OBBs
    for k, x0, y0, h0, r0 in zip(kinds_all, ex, ey, hds, rk):
        if k == 3:
            ax.plot(x0, y0, marker="o", ms=2.4, mfc=RED, mec="white",
                    mew=0.3, zorder=5)
            continue
        L, W = TYPE_SIZE[k]
        ang = h0 - ego["heading"]
        c, s = math.cos(ang), math.sin(ang)
        corners = np.array([[-L / 2, -W / 2], [L / 2, -W / 2],
                            [L / 2, W / 2], [-L / 2, W / 2]]) @ np.array([[c, -s], [s, c]]).T
        ax.add_patch(Polygon(corners + [x0, y0], closed=True,
                             facecolor=TYPE_COLOR[k], alpha=0.55,
                             edgecolor="#8B1A1A" if r0 > 0.30 else "#333333",
                             lw=0.6 if r0 > 0.30 else 0.3, zorder=4))

    # ego
    L, W = TYPE_SIZE[0]
    ax.add_patch(Rectangle((-L / 2, -W / 2), L, W, facecolor="#111111",
                           edgecolor="white", lw=0.5, zorder=6))
    ax.text(-L / 2 - 1.0, 0, "EGO", fontsize=4.6, ha="right", va="center")

    # pair-wise TTC to nearest neighbours
    hd_e = ego["heading"]
    vx_e, vy_e = ego["v"] * math.cos(hd_e), ego["v"] * math.sin(hd_e)
    cand = []
    for j, (x0, y0, kk, hv, vj) in enumerate(zip(ex, ey, kinds_all, hds, vv)):
        rng = math.hypot(x0, y0)
        if rng < 1e-6 or rng > 70:
            continue
        vx, vy = vj * math.cos(hv), vj * math.sin(hv)
        d_rng = ((x0 * (vx - vx_e) + y0 * (vy - vy_e)) / rng)
        ttc = -rng / d_rng if d_rng < -0.2 else np.inf
        cand.append((ttc, rng, x0, y0, kk))
    cand.sort(key=lambda q: q[1])
    for ttc, rng, x0, y0, kk in cand[:5]:
        ax.plot([0, x0], [0, y0], color=RED if ttc < 3 else SLATE,
                lw=0.55, ls="-" if ttc < 3 else ":", zorder=3)
        if np.isfinite(ttc) and ttc < 10:
            ax.text(x0 * 0.55, y0 * 0.55, f"{ttc:.1f}s", fontsize=4.3,
                    color=RED, ha="center", va="center",
                    bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.7))

    ax.set_xlim(-12, 58)
    ax.set_ylim(-28, 28)
    ax.set_aspect("equal")
    ax.set_xlabel("Longitudinal offset in ego frame (m)")
    ax.set_ylabel("Lateral offset (m)")
    ax.set_title(f"Interaction graph  ·  t = {t_star:.1f} s  ·  risk = {ego['risk']:.2f}",
                 fontsize=6.4, pad=3)
    tidy(ax)
    panel_label(ax, "e")

    # inset: TTC-DRAC phase plane
    ins = ax.inset_axes([0.56, 0.05, 0.41, 0.38])
    m2 = (d["ttc"] < 8) & (d["drac"] < 8) & (d["kind"] < 3)
    ins.scatter(d["ttc"][m2][::6], d["drac"][m2][::6], c=d["risk"][m2][::6],
                s=0.5, cmap="viridis", alpha=0.35, lw=0, vmin=0, vmax=0.4)
    ins.axvline(1.5, color=RED, lw=0.5, ls="--")
    ins.axhline(3.0, color=AMBER, lw=0.5, ls="--")
    ins.set_xlabel("TTC (s)", fontsize=4.6, labelpad=0.5)
    ins.set_ylabel("DRAC (m s$^{-2}$)", fontsize=4.6, labelpad=0.5)
    ins.tick_params(labelsize=4.2, length=1.2, width=0.35, pad=1)
    ins.set_facecolor("#F7F8FA")
    tidy(ins)


# ----------------------------------------------------------------------------
# Fig. 1 panel f -- surrogate safety distributions
# ----------------------------------------------------------------------------
def panel_distributions(ax, d, metrics) -> None:
    kind = d["kind"].astype(int)
    ttc = d["ttc"]
    m = (ttc < 3.0) & (ttc > 0.05) & (kind < 3)
    data = [np.log10(ttc[m & (kind == k)]) for k in (0, 1, 2)]
    labels = [f"{TYPE_NAME[k]}\nn={int((m & (kind == k)).sum())}" for k in (0, 1, 2)]
    parts = ax.violinplot(data, positions=[0, 1, 2], widths=0.72,
                          showextrema=False, showmedians=False)
    for body, k in zip(parts["bodies"], (0, 1, 2)):
        body.set_facecolor(TYPE_COLOR[k])
        body.set_edgecolor("#222222")
        body.set_linewidth(0.4)
        body.set_alpha(0.45)
    rng = np.random.default_rng(0)
    for pos, arr, k in zip([0, 1, 2], data, (0, 1, 2)):
        if arr.size:
            sub = arr[:: max(1, arr.size // 220)]
            ax.plot(pos + rng.normal(0, 0.075, sub.size), sub, ".", ms=1.0,
                    color=TYPE_COLOR[k], alpha=0.55, rasterized=True)
            ax.plot([pos - 0.28, pos + 0.28], [np.median(arr)] * 2,
                    color="#111111", lw=0.9)
    ax.axhline(np.log10(1.5), color=RED, lw=0.6, ls="--")
    ax.text(2.42, np.log10(1.5), "TTC 1.5 s", color=RED, fontsize=4.8,
            va="bottom", ha="right")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(labels)
    ax.set_ylabel("TTC (s)")
    ax.set_ylim(np.log10(0.9), np.log10(3.25))
    ax.set_yticks(np.log10([1.0, 1.25, 1.5, 2.0, 2.5, 3.0]))
    ax.set_yticklabels(["1.0", "1.25", "1.5", "2.0", "2.5", "3.0"])
    ax.set_title("Conflict-severity distributions (TTC < 3 s)", fontsize=6.4, pad=3)
    tidy(ax)
    panel_label(ax, "f")


# ----------------------------------------------------------------------------
# Fig. 1 panel g -- ROC and PR
# ----------------------------------------------------------------------------
def _auc(y, s):
    """Tie-aware (Mann–Whitney) AUC."""
    if HAVE_SCIPY:
        from scipy.stats import rankdata

        r = rankdata(s)
        npos = float(np.sum(y))
        nneg = float(len(y) - npos)
        if npos == 0 or nneg == 0:
            return 0.5
        return float((r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))
    # fallback: trapezoidal ROC (ties resolved arbitrarily)
    fpr, tpr, _ = _roc_curve(y, s)
    return float(np.trapezoid(tpr, fpr))


def _roc_curve(y, s):
    order = np.argsort(-s, kind="mergesort")
    y, s = y[order], s[order]
    last = np.r_[np.where(np.diff(s) != 0)[0], len(s) - 1]
    tp = np.cumsum(y)[last]
    fp = np.cumsum(1 - y)[last]
    tpr = np.concatenate(([0.0], tp / max(tp[-1], 1)))
    fpr = np.concatenate(([0.0], fp / max(fp[-1], 1)))
    return fpr, tpr, 0.0


def panel_roc(ax, ev) -> None:
    y = np.asarray(ev["roc_y"], dtype=float)
    sp = np.asarray(ev["roc_prob"], dtype=float)
    sb = np.asarray(ev["roc_base"], dtype=float)
    f_m, t_m, _ = _roc_curve(y, sp)
    f_b, t_b, _ = _roc_curve(y, sb)
    auc_m = float(ev["model"]["auc"])
    auc_b = float(ev["baseline_ttc"]["auc"])
    ax.plot(f_b, t_b, color=AMBER, lw=0.9, ls="--",
            label=f"TTC rule  AUC = {auc_b:.3f}")
    ax.plot(f_m, t_m, color=BLUE, lw=1.1,
            label=f"Graph Transformer  AUC = {auc_m:.3f}")
    ax.fill_between(f_m, t_m, f_m, color=BLUE, alpha=0.08, lw=0)
    ax.plot([0, 1], [0, 1], color=GREY, lw=0.5, ls=":")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("False-positive rate")
    ax.set_ylabel("True-positive rate")
    ax.set_title(f"Risk-warning performance (n = {int(ev['n_samples']):,})",
                 fontsize=6.4, pad=3)
    ax.legend(loc="lower right", handlelength=1.6, borderaxespad=0.2)
    tidy(ax)

    # PR inset
    ins = ax.inset_axes([0.13, 0.54, 0.37, 0.38])
    for s, col, ls in ((sb, AMBER, "--"), (sp, BLUE, "-")):
        order = np.argsort(-s, kind="mergesort")
        yy = y[order]
        tp = np.cumsum(yy)
        prec = tp / np.maximum(np.arange(1, len(yy) + 1), 1)
        rec = tp / max(tp[-1], 1)
        ins.plot(rec, prec, color=col, lw=0.8, ls=ls)
    ins.set_xlim(0, 1)
    ins.set_ylim(0, 1.02)
    ins.set_xlabel("Recall", fontsize=4.6, labelpad=0.5)
    ins.set_ylabel("Precision", fontsize=4.6, labelpad=0.5)
    ins.tick_params(labelsize=4.2, length=1.2, width=0.35, pad=1)
    ins.set_title("PR", fontsize=4.8, pad=1)
    ins.set_facecolor("#F7F8FA")
    tidy(ins)
    panel_label(ax, "g")


# ----------------------------------------------------------------------------
# Fig. 1 panel h -- risk heat map
# ----------------------------------------------------------------------------
def panel_heatmap(ax, d) -> None:
    bins = np.arange(0, 155, 5)
    lane = d["lane"].astype(int)
    risk = d["risk"]
    rows = [(0, "EB inner"), (1, "EB outer"), (2, "WB inner"), (3, "WB outer"),
            (4, "NB approach"), (5, "SB approach"), (6, "Left turn")]
    mat = np.full((len(rows), len(bins) - 1), np.nan)
    for i, (li, _) in enumerate(rows):
        for j in range(len(bins) - 1):
            m = (lane == li) & (d["t"] >= bins[j]) & (d["t"] < bins[j + 1])
            if m.sum() > 8:
                mat[i, j] = np.mean(risk[m])
    z = np.full_like(mat, np.nan)
    for i in range(mat.shape[0]):
        row = mat[i]
        ok = np.isfinite(row)
        if ok.sum() > 2:
            mu, sd = np.nanmean(row), np.nanstd(row)
            if sd > 1e-9:
                z[i] = (row - mu) / sd
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#EDEFF2")
    im = ax.imshow(z, aspect="auto", cmap=cmap, vmin=-2.5, vmax=2.5,
                   interpolation="nearest")
    ax.set_xticks(np.arange(0, mat.shape[1] + 1, 4) - 0.5)
    ax.set_xticklabels([f"{int(v)}" for v in bins[::4]])
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[1] for r in rows])
    ax.set_xlabel("Time bin (5 s)")
    ax.set_ylabel("Road entity")
    ax.set_title("Standardised risk field, entity × time", fontsize=6.4, pad=3)
    ax.set_xticks(np.arange(-0.5, mat.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
    ax.grid(which="minor", color="white", lw=0.3)
    ax.tick_params(which="minor", length=0)
    cb = ax.inset_axes([1.03, 0.10, 0.035, 0.80])
    cbar = plt.colorbar(im, cax=cb)
    cbar.set_label("z-score", fontsize=5.0, labelpad=2)
    cbar.ax.tick_params(labelsize=4.6, length=1.4, width=0.4)
    cbar.outline.set_linewidth(0.4)
    tidy(ax)
    panel_label(ax, "h", dx=-0.30)


# ----------------------------------------------------------------------------
# Fig. 1 panel i -- closed-loop generalisation
# ----------------------------------------------------------------------------
def panel_generalisation(ax, hist) -> None:
    rows = hist["history"]
    rows = [r for r in rows if r["test_auc"] is not None]
    it = np.array([r["iteration"] for r in rows])
    auc = np.array([r["test_auc"] for r in rows])
    base = np.array([r["baseline_auc"] for r in rows])
    f1 = np.array([r["test_f1"] for r in rows])
    ns = np.array([r["train_samples"] for r in rows])

    ax.bar(it, ns / 1000.0, width=0.42, color=LIGHT, edgecolor=GREY, lw=0.4,
           label="Training samples")
    ax.set_ylabel("Training samples (×10$^3$)")
    ax.set_ylim(0, max(ns / 1000.0) * 1.75)
    ax.set_xlabel("Closed-loop iteration")

    ax2 = ax.twinx()
    ax2.plot(it, auc, color=BLUE, marker="o", ms=2.6, lw=1.1,
             label="Model AUC")
    ax2.plot(it, base, color=AMBER, marker="s", ms=2.2, lw=0.9, ls="--",
             label="TTC baseline AUC")
    ax2.plot(it, f1, color=GREEN, marker="^", ms=2.2, lw=0.8, ls=":",
             label="Model F1")
    ax2.set_ylabel("Score")
    ax2.set_ylim(0.35, 1.02)
    ax2.set_xticks(it)
    for x, y in zip(it, auc):
        ax2.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                     xytext=(0, 5), ha="center", fontsize=5.0, color=BLUE)
    for x, y, n in zip(it, base, ns):
        ax2.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                     xytext=(0, -8), ha="center", fontsize=4.8, color=AMBER)
    ax2.axhline(0.90, color=BLUE, lw=0.45, ls=":")
    ax2.text(it[-1] + 0.32, 0.905, "AUC 0.90", fontsize=4.7, color=BLUE,
             va="bottom", ha="right")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, 1.005),
              ncol=4, handlelength=1.5, borderaxespad=0.3, columnspacing=1.4)
    ax.set_title("Data-efficient closed-loop training: AUC rises while the "
                 "rule baseline drifts", fontsize=6.4, pad=16)
    tidy(ax)
    tidy(ax2)
    panel_label(ax, "i", dx=-0.055, dy=1.10)


# ----------------------------------------------------------------------------
# Fig. 1 assembly
# ----------------------------------------------------------------------------
def build_fig1(d, ev, metrics, hist, con) -> Path:
    fig = plt.figure(figsize=(7.2, 8.5))
    gs = GridSpec(4, 3, figure=fig, height_ratios=[1.18, 1.42, 1.30, 1.02],
                  wspace=0.62, hspace=0.62, left=0.075, right=0.955,
                  top=0.965, bottom=0.055)

    ax_a = fig.add_subplot(gs[0, :2])
    panel_scenario(ax_a, d, metrics)
    panel_label(ax_a, "a")

    panel_lane_change(fig, gs[0, 2], d)

    ax_c = fig.add_subplot(gs[1, 0])
    panel_timeseries(ax_c, d, con)

    ax_d = fig.add_subplot(gs[1, 1])
    panel_spacetime(ax_d, d)

    ax_e = fig.add_subplot(gs[1, 2])
    panel_interaction(ax_e, d, metrics)

    ax_f = fig.add_subplot(gs[2, 0])
    panel_distributions(ax_f, d, metrics)

    ax_g = fig.add_subplot(gs[2, 1])
    panel_roc(ax_g, ev)

    ax_h = fig.add_subplot(gs[2, 2])
    panel_heatmap(ax_h, d)

    ax_i = fig.add_subplot(gs[3, :])
    panel_generalisation(ax_i, hist)

    OUT.mkdir(parents=True, exist_ok=True)
    png = OUT / "fig1.png"
    fig.savefig(png, facecolor="white")
    fig.savefig(OUT / "fig1.pdf", facecolor="white")
    plt.close(fig)
    return png


# ----------------------------------------------------------------------------
# Fig. 2 panels
# ----------------------------------------------------------------------------
def panel_cycle_rose(ax, con) -> None:
    ax.set_theta_zero_location("E")
    ax.set_theta_direction(1)
    nb = 28
    edges = np.linspace(0, CYCLE, nb + 1)
    cyc = con["time"] % CYCLE
    cnt, _ = np.histogram(cyc, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    widths = np.diff(edges) * 0.92
    theta = 2 * np.pi * centers / CYCLE
    rmax = max(cnt.max(), 1) * 1.35
    # phase wedges
    phase_colors = {"ew": GREEN, "left": PURPLE, "ns": BLUE, "ped": RED,
                    "allred": "#BBBBBB"}
    acc = 0.0
    for name, state, dur in PHASES:
        th0 = 2 * np.pi * acc / CYCLE
        th1 = 2 * np.pi * (acc + dur) / CYCLE
        ax.bar(0.5 * (th0 + th1), rmax, width=(th1 - th0) * 0.98, bottom=0,
               color=phase_colors[name], alpha=0.10, lw=0, zorder=0)
        acc += dur
    bars = ax.bar(theta, cnt, width=2 * np.pi * widths / CYCLE,
                  color=plt.get_cmap("Reds")(0.35 + 0.55 * cnt / max(cnt.max(), 1)),
                  edgecolor="#333333", lw=0.3, zorder=3)
    labels = [("EW green", 11), ("EW left", 31), ("NS green", 45),
              ("Pedestrian", 61)]
    for txt, tc in labels:
        ang = 2 * np.pi * tc / CYCLE
        ax.text(ang, rmax * 1.02, txt, fontsize=4.4, ha="center", va="center",
                rotation=np.degrees(ang), rotation_mode="anchor", color="#333333")
    ax.set_ylim(0, rmax * 1.10)
    ax.set_yticks([2, 4, 6])
    ax.set_yticklabels(["2", "4", "6"], fontsize=4.2)
    ax.set_rlabel_position(100)
    ax.minorticks_off()
    ax.set_xticks([])
    ax.set_title("Conflict occurrence by signal-cycle phase", fontsize=6.4,
                 pad=6)
    ax.spines["polar"].set_linewidth(0.5)
    panel_label(ax, "a", dx=-0.22, dy=1.06)


def panel_fundamental(ax, d) -> None:
    t = d["t"]
    x = d["x"]
    v = d["v"]
    lane = d["lane"].astype(int)
    kind = d["kind"].astype(int)
    tb = np.arange(0, 151, 10)
    xb = np.arange(0, 1001, 100)
    dens, spd = [], []
    for i in range(len(tb) - 1):
        for j in range(len(xb) - 1):
            m = ((t >= tb[i]) & (t < tb[i + 1]) & (x >= xb[j]) & (x < xb[j + 1])
                 & np.isin(lane, (0, 1)) & (kind < 3))
            n = m.sum() / 100.0  # mean vehicle count (10 s at 10 Hz records)
            if n >= 2:
                dens.append(n / (0.1 * 2))  # veh km-1 lane-1
                spd.append(np.mean(v[m]) * 3.6)
    dens, spd = np.array(dens), np.array(spd)
    ax.scatter(dens, spd, s=3.0, c=BLUE, alpha=0.35, lw=0, rasterized=True)

    # binned median
    bins = np.arange(0, 70, 5)
    bx, by = [], []
    for b0 in bins[:-1]:
        m = (dens >= b0) & (dens < b0 + 5)
        if m.sum() > 4:
            bx.append(np.median(dens[m]))
            by.append(np.median(spd[m]))
    if len(bx) > 2:
        ax.plot(bx, by, color="#111111", marker="o", ms=1.8, lw=0.8)

    def greenshields(k, vf, kj):
        return vf * np.clip(1 - k / kj, 0, None)

    if HAVE_SCIPY and len(dens) > 20:
        try:
            popt, _ = curve_fit(greenshields, dens, spd, p0=[55, 90],
                                bounds=([10, 20], [120, 250]))
            kk = np.linspace(0, max(dens.max(), 55) * 1.05, 200)
            pred = greenshields(dens, *popt)
            r2 = 1 - np.sum((spd - pred) ** 2) / max(
                np.sum((spd - spd.mean()) ** 2), 1e-9)
            ax.plot(kk, greenshields(kk, *popt), color=RED, lw=1.0,
                    label=(f"Greenshields fit  $v_f$={popt[0]:.0f}, "
                           f"$k_j$={popt[1]:.0f}  ($R^2$={r2:.2f})"))
            ax.legend(loc="upper right", handlelength=1.4, borderaxespad=0.2)
        except Exception:
            pass
    ax.set_xlabel("Density (veh km$^{-1}$ lane$^{-1}$)")
    ax.set_ylabel("Space-mean speed (km h$^{-1}$)")
    ax.set_xlim(0, max(75, dens.max() * 1.05))
    ax.set_ylim(0, 60)
    ax.set_title("Emergent speed–density relation (eastbound)", fontsize=6.4,
                 pad=3)
    tidy(ax)
    panel_label(ax, "b")


def panel_idm_parity(ax, d) -> None:
    with open(RUN / "calibration.json", encoding="utf-8") as fh:
        cal = json.load(fh)["params"]
    v = d["v"][::4]
    gap = d["gap"][::4]
    dv = d["rel_v"][::4]
    a_obs = d["a"][::4]
    kind = d["kind"][::4]
    m = (kind < 3) & (gap < 80) & (gap > 0.3) & (np.abs(a_obs) < 8) & (v > 0.5)
    v, gap, dv, a_obs = v[m], gap[m], dv[m], a_obs[m]

    s_star = cal["s0"] + np.maximum(
        0.0, v * cal["T"] + v * dv / (2 * math.sqrt(cal["a"] * cal["b"])))
    a_pred = cal["a"] * (1 - (v / cal["v0"]) ** 4 - (s_star / np.maximum(gap, 0.05)) ** 2)
    ok = np.isfinite(a_pred) & (np.abs(a_pred) < 10)
    a_pred, a_obs = a_pred[ok], a_obs[ok]
    hb = ax.hexbin(a_pred, a_obs, gridsize=45, cmap="Blues", mincnt=1,
                   bins="log", linewidths=0)
    lim = (-4.2, 4.2)
    ax.plot(lim, lim, color=RED, lw=0.7, ls="--")
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xlabel("IDM-predicted acceleration (m s$^{-2}$)")
    ax.set_ylabel("Recorded acceleration (m s$^{-2}$)")
    ss_res = np.sum((a_obs - a_pred) ** 2)
    ss_tot = np.sum((a_obs - a_obs.mean()) ** 2)
    r2 = 1 - ss_res / max(ss_tot, 1e-12)
    rmse = float(np.sqrt(np.mean((a_obs - a_pred) ** 2)))
    ax.text(0.03, 0.96, f"R$^2$ = {r2:.2f}\nRMSE = {rmse:.2f} m s$^{{-2}}$\n"
            f"n = {len(a_pred):,}", transform=ax.transAxes, va="top",
            fontsize=5.0)
    ax.set_title("Car-following calibration (IDM)", fontsize=6.4, pad=3)
    tidy(ax)
    panel_label(ax, "c")


def panel_run_heatmap(ax, hist, manifest) -> None:
    runs = [r for r in hist["history"]]
    names = [r["run"] for r in runs]
    keys = [("avg_speed_kmh", "Speed"), ("throughput_vph", "Throughput"),
            ("conflict_rate_per_veh_km", "Confl. rate"),
            ("min_clearance_m", "Clearance"), ("min_ttc_s", "Min. TTC"),
            ("max_risk", "Max. risk"), ("lane_changes", "Lane chg."),
            ("cross_pet_s", "Cross PET")]
    mat = np.zeros((len(keys), len(runs)))
    for j, r in enumerate(runs):
        met = manifest[j]["metrics"]
        for i, (k, _) in enumerate(keys):
            val = met.get(k, np.nan)
            mat[i, j] = np.nan if val is None else float(val)
    z = (mat - np.nanmean(mat, axis=1, keepdims=True)) / np.maximum(
        np.nanstd(mat, axis=1, keepdims=True), 1e-9)
    cmap = plt.get_cmap("RdBu_r").copy()
    im = ax.imshow(z, aspect="auto", cmap=cmap, vmin=-1.8, vmax=1.8)
    ax.set_xticks(range(len(runs)))
    ax.set_xticklabels(names, rotation=0)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([k[1] for k in keys])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            txt = (f"{mat[i, j]:.2f}" if abs(mat[i, j]) < 10
                   else f"{mat[i, j]:.0f}")
            ax.text(j, i, txt, ha="center", va="center",
                    fontsize=4.4, color="#111111")
    ax.set_xticks(np.arange(-0.5, len(runs), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(keys), 1), minor=True)
    ax.grid(which="minor", color="white", lw=0.5)
    ax.tick_params(which="minor", length=0)
    ax.set_xlabel("Closed-loop run (independent seed)")
    ax.set_title("Operational indicators across runs (colour = within-row z-score)",
                 fontsize=6.4, pad=3)
    cb = ax.inset_axes([1.015, 0.05, 0.03, 0.9])
    cbar = plt.colorbar(im, cax=cb)
    cbar.set_label("z-score", fontsize=5.0, labelpad=2)
    cbar.ax.tick_params(labelsize=4.6, length=1.4, width=0.4)
    cbar.outline.set_linewidth(0.4)
    tidy(ax)
    panel_label(ax, "d", dx=-0.14)


def panel_radar(ax, hist, manifest) -> None:
    runs = hist["history"]
    names = [r["run"] for r in runs]
    keys = [("avg_speed_kmh", "Speed"), ("throughput_vph", "Throughput"),
            ("min_clearance_m", "Clearance"), ("min_ttc_s", "Min. TTC"),
            ("cross_pet_s", "PET"), ("max_risk", "Safety margin")]
    vals = np.zeros((len(keys), len(runs)))
    for j, r in enumerate(runs):
        for i, (k, _) in enumerate(keys):
            v = manifest[j]["metrics"].get(k)
            vals[i, j] = np.nan if v is None else float(v)
    norm = np.zeros_like(vals)
    for i in range(len(keys)):
        row = vals[i]
        lo, hi = np.nanmin(row), np.nanmax(row)
        norm[i] = (row - lo) / max(hi - lo, 1e-9) * 0.75 + 0.15
    angles = np.linspace(0, 2 * np.pi, len(keys), endpoint=False)
    angles = np.concatenate([angles, angles[:1]])
    colors = [BLUE, GREEN, AMBER, RED]
    axp = ax
    axp.set_theta_zero_location("N")
    axp.set_theta_direction(-1)
    for j, (name, col) in enumerate(zip(names, colors)):
        r = np.concatenate([norm[:, j], norm[:1, j]])
        axp.plot(angles, r, color=col, lw=0.8, label=name)
        axp.fill(angles, r, color=col, alpha=0.06, lw=0)
    axp.set_xticks(angles[:-1])
    axp.set_xticklabels([k[1] for k in keys], fontsize=4.8)
    axp.set_yticklabels([])
    axp.set_ylim(0, 1.02)
    axp.tick_params(pad=1)
    axp.legend(loc="lower center", bbox_to_anchor=(0.5, -0.30), ncol=2,
               handlelength=1.2, columnspacing=0.9, fontsize=4.6)
    axp.set_title("Normalised indicator profile per run", fontsize=6.4, pad=8)
    axp.spines["polar"].set_linewidth(0.5)
    panel_label(axp, "e", dx=-0.18, dy=1.10)


# ----------------------------------------------------------------------------
# Fig. 2 assembly
# ----------------------------------------------------------------------------
def build_fig2(d, con, hist, manifest) -> Path:
    fig = plt.figure(figsize=(7.2, 6.4))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.0, 0.95],
                  wspace=0.55, hspace=0.30, left=0.08, right=0.925,
                  top=0.93, bottom=0.115)
    ax_a = fig.add_subplot(gs[0, 0], projection="polar")
    panel_cycle_rose(ax_a, con)

    ax_b = fig.add_subplot(gs[0, 1])
    panel_fundamental(ax_b, d)

    ax_c = fig.add_subplot(gs[0, 2])
    panel_idm_parity(ax_c, d)

    ax_d = fig.add_subplot(gs[1, :2])
    panel_run_heatmap(ax_d, hist, manifest)

    ax_e = fig.add_subplot(gs[1, 2], projection="polar")
    panel_radar(ax_e, hist, manifest)

    OUT.mkdir(parents=True, exist_ok=True)
    png = OUT / "fig2.png"
    fig.savefig(png, facecolor="white")
    fig.savefig(OUT / "fig2.pdf", facecolor="white")
    plt.close(fig)
    return png


# ----------------------------------------------------------------------------
def main() -> None:
    setup_style()
    d = load_traj(RUN / "trajectory.npz")
    ev = load_eval()
    metrics = load_metrics()
    con = load_conflicts()
    with open(LOOP / "history.json", encoding="utf-8") as fh:
        hist = json.load(fh)
    with open(LOOP / "store" / "manifest.json", encoding="utf-8") as fh:
        manifest = json.load(fh)
    p1 = build_fig1(d, ev, metrics, hist, con)
    p2 = build_fig2(d, con, hist, manifest)
    print(f"wrote {p1}")
    print(f"wrote {p2}")


if __name__ == "__main__":
    main()
