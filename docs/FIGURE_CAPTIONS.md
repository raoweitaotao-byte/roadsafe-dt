# 期刊风格图注与结果文本（Fig. 1 / Fig. 2）

> **数据性质声明（必读）**
> 本文所有曲线、分布、热图与指标均来自本仓库 `runs/v03` 与 `runs/loop_v03_final2`
> 的**合成微观交通仿真**（synthetic simulation），用于方法验证与可复现演示。
> 它们**不是**实测交通数据、**不是**实车/路侧感知结果，也**不能**外推为真实道路的
> 安全水平或模型泛化能力。图中出现的"prediction / calibration / validation"
> 均指**仿真内部**的拟合与回测，不构成现场标定。

图件由 `python scripts/make_journal_figures.py` 生成，输出
`docs/figures/fig1.png|pdf`、`docs/figures/fig2.png|pdf`（600 dpi，白底，Arial/DejaVu Sans，
面板字母 a–i、a–e，细边框、内向刻度）。

---

## Fig. 1 | 数字孪生走廊的系统级行为、轨迹约束与风险预警

**English caption**

**Fig. 1 | System-level behaviour, trajectory constraints and risk warning in a synthetic digital-twin corridor.**
**a**, Plan view of the simulated 1,000 m dual-carriageway corridor with a four-phase signalised intersection at x = 300 m, a signalised crosswalk, a protected left-turn arc (radius 7 m), and a 180 m work zone in the outer eastbound lane; vehicle glyphs are drawn at t = 133.4 s (47 vehicles, 8 pedestrians) and coloured by road-user type. **b**, Measured versus prescribed quintic lane-change profile for vehicle 76 (lateral offset D = 3.5 m, fitted duration T = 5.1 s): lateral position y(t), lateral acceleration a_y(t) with the ±1.5 m s⁻² bound, and lateral jerk with the ±1.5 m s⁻³ bound that sets T. **c**, One-second mean speed with the P10–P90 band (left axis) and conflict counts per 5 s (right axis); shading marks the eastbound-through green/yellow/red states of the 70 s signal cycle. **d**, Space–time speed field of the two eastbound lanes; red shading indicates eastbound-through red intervals and dashed lines bound the work zone. **e**, Interaction-graph snapshot at the maximum-risk instant (t = 126.5 s, risk = 0.41), with oriented bounding boxes in the ego frame, range rings and pair-wise TTC labels; inset, TTC–DRAC phase plane coloured by risk. **f**, Distributions of TTC < 3 s samples by road-user type (car n = 1,989; truck n = 270; e-bike n = 203), with medians and the 1.5 s conflict threshold. **g**, ROC curves of the graph Transformer (AUC = 0.909) and the TTC rule baseline (AUC = 0.726) on 5,302 held-out windows; inset, precision–recall curves. **h**, Standardised risk field (row-wise z-score) for seven road entities over 5 s bins. **i**, Closed-loop generalisation: accumulated training samples (bars, left axis) and test AUC / F1 (lines, right axis) across independent simulation runs. All panels show simulation output, not field measurements.

**中文图注**

**图 1 | 合成数字孪生走廊的系统行为、轨迹约束与风险预警。**
**a**，1,000 m 双向城市主干路俯视图：x = 300 m 处为四相位信号交叉口、信号人行横道与半径 7 m 的受保护左转圆弧，x = 520–700 m 为东行外侧车道施工区；车辆按道路使用者类型着色，快照时刻 t = 133.4 s（47 辆车、8 名行人）。**b**，76 号车实测换道轨迹与五次多项式规划轨迹对比：横向位移 D = 3.5 m、拟合时长 T = 5.1 s；中图为横向加速度及 ±1.5 m s⁻² 约束，下图为横向 jerk 及决定 T 的 ±1.5 m s⁻³ 约束。**c**，1 s 平均车速与 P10–P90 带（左轴）、每 5 s 冲突事件数（右轴）；底色为 70 s 信号周期内东西直行的绿/黄/红状态。**d**，东行两条车道的时空速度场；红色阴影为东西直行红灯区间，虚线为施工区边界。**e**，最大风险时刻（t = 126.5 s，risk = 0.41）的交互图快照：以自车为原点的有向包围盒、距离环与成对 TTC 标注；插图为按风险着色的 TTC–DRAC 相平面。**f**，TTC < 3 s 样本按车型的分布（小汽车 n = 1,989；货车 n = 270；电动自行车 n = 203），横线与 1.5 s 冲突阈值对应。**g**，交互图 Transformer（AUC = 0.909）与 TTC 规则基线（AUC = 0.726）在 5,302 个留出窗口上的 ROC；插图为 PR 曲线。**h**，七类道路实体在 5 s 时间箱上的标准化风险场（按行 z-score）。**i**，闭环泛化：累计训练样本（柱，左轴）与测试 AUC / F1（线，右轴）随独立仿真轮次的变化。所有面板均为仿真结果，非实测。

---

## Fig. 2 | 冲突相位结构、宏观关系与标定/稳健性检查

**English caption**

**Fig. 2 | Conflict phasing, emergent macroscopic relations and calibration/robustness checks.**
**a**, Polar histogram of the 66 recorded rear-end conflicts by position within the 70 s signal cycle; background sectors mark the eastbound-through, left-turn, north–south and pedestrian phases. **b**, Emergent speed–density relation for the eastbound lanes (10 s × 100 m cells), with binned medians and a descriptive Greenshields fit (v_f = 37 km h⁻¹, k_j = 60 veh km⁻¹ lane⁻¹, R² = 0.28); the fit is exploratory and the scatter is large. **c**, IDM calibration parity plot of predicted versus recorded acceleration for 12,064 sampled frames using the calibrated parameters (v₀ = 21.24 m s⁻¹, T = 0.74 s, a = 0.80 m s⁻², b = 2.13 m s⁻², s₀ = 1.41 m; R² = 0.54, RMSE = 0.47 m s⁻²). **d**, Operational indicators for four independent closed-loop runs (colour, within-row z-score; annotations, absolute values). **e**, Normalised indicator profile of the four runs (per-indicator min–max scaling across runs; a profile comparison, not an absolute score). All values are simulation output.

**中文图注**

**图 2 | 冲突的相位结构、宏观涌现关系与标定/稳健性检查。**
**a**，66 起追尾冲突在 70 s 信号周期内的极坐标分布；背景扇区标示东西直行、左转、南北直行与行人相位。**b**，东行车道涌现的速度–密度关系（10 s × 100 m 单元），黑点为分箱中位数，红线为描述性 Greenshields 拟合（v_f = 37 km h⁻¹，k_j = 60 veh km⁻¹ lane⁻¹，R² = 0.28）；该拟合仅作趋势参考，散点离散度较大。**c**，用标定参数（v₀ = 21.24 m s⁻¹、T = 0.74 s、a = 0.80 m s⁻²、b = 2.13 m s⁻²、s₀ = 1.41 m）对 12,064 个抽样帧的 IDM 预测加速度–记录加速度一致性（R² = 0.54，RMSE = 0.47 m s⁻²）。**d**，四次独立闭环运行的运行指标（颜色为行内 z-score，单元格内为绝对值）。**e**，四次运行的归一化指标剖面（按指标在四次运行间做 min–max 缩放，仅用于剖面比较，不代表绝对评分）。所有数值均为仿真输出。

---

## 结果文本（中文草稿，可直接改写入论文/答辩稿）

> 以下数值均来自本仓库的**合成仿真**。写作时应保留"simulation / synthetic"限定词，
> 不应表述为"实测""现场验证"或"真实道路性能"。

### 1. 场景与宏观运行

我们在一条 1,000 m 长的双向四车道城市主干路上构建了数字孪生走廊，包含
x = 300 m 的四相位信号交叉口（东西直行 22 s / 黄 3 s / 全红 2 s；东西受保护左转
8 s / 黄 3 s；南北直行 10 s / 黄 3 s；行人绿 12 s / 闪绿 3 s，周期 70 s）、
信号人行横道、半径 7 m 的左转圆弧，以及 x = 520–700 m 的外侧车道施工区。
150 s、10 ms 步长的仿真共发车 119 辆、驶离 68 辆，平均车速 25.8 km/h，
通行能力 1,632 veh/h；记录到 66 起 TTC < 1.5 s 的冲突事件（0.243 起 / veh·km），
最小 TTC 为 1.01 s，最小几何净距 0.610 m，碰撞事件为 0。
这些量级与一条受信号与施工扰动的主干路在**仿真设定**下的预期一致；
它们不用于推断真实道路的事故率。

### 2. 换道轨迹的约束验证

换道横移采用满足六边界条件的五次多项式（起止横向速度与加速度均为 0）。
以 76 号车为例（D = 3.5 m），对记录轨迹做最小二乘时长拟合得到 T = 5.1 s，
规划曲线与记录横向位移的偏差在 0.05 m 量级（图 1b 上图）。
在该时长下，横向加速度峰值约 0.78 m s⁻²，低于 1.5 m s⁻² 上限；
横向 jerk 峰值被约束在 1.5 m s⁻³，正是该约束决定了换道时长。
换言之，v0.3 的换道不是"看起来平滑"，而是**由 jerk 上界反解出的可行最短时长**，
且横向加速度、jerk 与航向角三类约束在轨迹上同时可核验。

### 3. 风险预警性能

以 0.32 s 历史窗口预测未来 2 s 是否出现 TTC < 3 s 的冲突，在 5,302 个留出窗口
（正样本 21.1%）上，交互图 Transformer 的 AUC 为 0.909，TTC 规则基线为 0.726；
F1 由 0.503 提升到 0.639，召回率由 0.428 提升到 0.815，精确率由 0.608 降至 0.526。
这一取舍符合预警场景"宁可多报、不可漏报"的偏好，但精确率的下降意味着
误报成本需要在部署层面单独评估。
需要强调：该对比是**同一仿真分布内的留出评估**，度量的是同场景拟合，
不是跨城市、跨天气或跨传感模态的泛化。

### 4. 闭环数据效率

在四次独立种子的闭环运行中，累计训练样本由 2.7 k 增至 7.3 k，
测试 AUC 由 0.799 升至 0.910（第 3 轮）后稳定在 0.909（第 4 轮），
同期规则基线在 0.698–0.779 间波动。AUC 的抬升主要发生在第 2→3 轮，
第 4 轮在样本增加 42% 的情况下未继续提升，说明**当前模型容量/场景多样性**
而非样本总量已成为瓶颈。该结论只适用于本仓库的场景生成器。

### 5. 冲突结构与交互图

66 起冲突全部为追尾型，且在信号周期内呈明显的相位聚集（图 2a）：
冲突更集中于相位切换与排队消散阶段，而非均匀分布。
图 1e 的交互图快照展示了自车与同向、对向、交叉车辆及行人的相对几何与成对 TTC；
这类全道路使用者表示是模型相对"只看当前 TTC"的基线获得更高召回率的结构性原因，
但**因果关系仍需消融实验**（例如移除行人/交叉车邻居后比较 AUC）才能确认。

### 6. 局限与不声称的内容

- 全部结果为**合成仿真**；IDM 标定使用本仓库轨迹（RMSE = 0.568 m s⁻²），
  参考轨迹为按公开统计生成的 `synthetic-reference`，**不是** NGSIM/HighD 实测。
- 交叉口为**单点固定配时**，无干线协调、感应控制、右转渠化或二次过街。
- 速度为**路段级宏观涌现**，未与任何具体城市路段逐车校核。
- 图 2b 的 Greenshields 拟合 R² 仅 0.28，只作为趋势示意；
  图 2e 的雷达图为运行间归一化剖面，不能当作绝对安全评分。
- 预测任务标签由 TTC 阈值定义，属于"接近事故"代理，**不等价于真实事故风险**。

---

## 复现

```bash
# 依赖：numpy / matplotlib / scipy
python scripts/make_journal_figures.py
```

脚本只读取以下既有产物，不重新仿真、不重新训练：

| 文件 | 用途 |
| --- | --- |
| `runs/v03/trajectory.npz` | 面板 a–f、h 的轨迹与风险场 |
| `runs/v03/conflicts.csv` | 面板 c 的冲突计数、图 2a 的相位玫瑰图 |
| `runs/v03/eval.json` | 面板 g 的 ROC/PR 与 AUC |
| `runs/v03/metrics.json` | 标题数字与一致性核对 |
| `runs/v03/calibration.json` | 图 2c 的 IDM 参数 |
| `runs/loop_v03_final2/history.json` | 面板 i、图 2d–e 的闭环结果 |
| `runs/loop_v03_final2/store/manifest.json` | 图 2d–e 的各轮运行指标 |
