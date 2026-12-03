# RoadSafe-DT · 道路安全数字孪生

> 高精度微观交通仿真 + 交通安全风险评价 + Transformer 风险预测

一个可完整复现的教学 / 研究型工程：在**双向多车道路段**上以**微秒时钟、毫秒步长**推进微观交通仿真，
用**安全替代指标（TTC / DRAC / THW）**与**几何碰撞检测**量化风险，再用一个**时空 Transformer**
从车辆历史状态中预测未来 2 秒内是否会发生高风险事件。

```text
交通需求建模 ──► 微观仿真引擎 ──► 安全评价 ──► 交互图 Transformer ──► 可视化报告
              (IDM+状态机)      (TTC/DRAC/OBB/PET)   (自注意力+跨车注意力)   (HTML + PNG)
```

> **v0.3.0**：继续突破 v0.2 的边界——
> **五次多项式最小 jerk 换道轨迹**（曲率/横向加速度/jerk/航向约束）、
> **四相位信号交叉口 + 受保护左转 + 圆弧转向轨迹 + 南北向直行**、
> **全道路使用者交互图**（对向车、交叉车、行人进入预测输入）、
> **自包含参考轨迹与离线回退**（真实数据下载失败也能复现全链路）。

---

## 1. 这个项目解决什么问题

交通安全分析长期面临一个矛盾：**真实事故是小样本、高成本、不可复现的**。
工程上通行的做法是先构造**交通冲突（Traffic Conflict）**这一"接近事故"的代理指标，
再在仿真中大量生成冲突样本，从而在**不制造真实事故**的前提下评估风险。

本项目把这条链路做完整：

| 环节 | 做法 | 产出 |
| --- | --- | --- |
| 交通流生成 | IDM 跟驰 + MOBIL 换道 + 异构车型（小汽车 / 货车 / 电动自行车） | 逐帧车辆轨迹 |
| 换道轨迹 | **五次多项式最小 jerk**横向剖面 + 曲率/横向加速度/jerk/航向约束 + 双车道跟驰 | 满足约束的连续换道轨迹 |
| 交叉口 | **四相位**信号（东西直行 / 东西左转 / 南北直行 / 行人）+ 行人过街（VRU） | 十字交叉车流与车-人冲突 |
| 转向轨迹 | 受保护左转**四分之一圆弧**；转向车并入南北引道，而非凭空消失 | 连续转向轨迹 |
| 驾驶员 | 状态机（正常/分心/疲劳）+ 对数正态反应时间 | 认知层面的风险诱因 |
| 场景扰动 | 施工区强制换道（双向封闭端建模）+ 驾驶员分心/疲劳 | 高密度冲突样本 |
| 风险量化 | TTC、DRAC、THW、**PET（车-人 + 交叉流向）**、风险合成函数 | 每车每帧风险值 [0,1] |
| 几何校验 | OBB + 分离轴定理 + 连续碰撞检测 + 硬性非穿透约束 | 毫米级最小净距、碰撞事件 |
| 风险预测 | 时空 Transformer + **全道路使用者交互图注意力** | 未来 2 s 冲突概率 |
| 参数标定 | Nelder–Mead 拟合 IDM + NGSIM/HighD 接口 + 合成参考数据 | 可复现的标定结果 |
| 数据沉淀 | 每次仿真入库，可累积复用 | 可增量训练的数据仓库 |
| 结果交付 | 俯视图 / 风险曲线 / ROC / 迭代曲线 / HTML 报告 | 可直接展示的成果 |

---

## 2. 精度说明（请先读这一节）

简历或答辩里写"毫米级、毫秒级"时，**必须区分两种精度**，否则会被追问穿帮：

### 2.1 本项目能做到的（仿真数值精度）

| 维度 | 实现方式 | 可验证指标 |
| --- | --- | --- |
| 时间 | `SimClock` 以**整数微秒**为内部时间基，`t_us = steps × dt_us`，不做浮点累加 | 1 ms 步长下运行 100 万步，累计误差**严格为 0**（见 `tests/test_core.py`） |
| 步长 | `dt` 可配置，默认 **10 ms**，可设 **1 ms** | `--dt 0.001` |
| 几何 | `Vec2` / `OBB` 使用 IEEE-754 双精度 | 碰撞容差默认 **1 mm**（`collision_tol`） |
| 碰撞 | 分离轴定理 + 时间子步采样（连续碰撞检测） | 输出最小几何净距，精确到 0.1 mm |

### 2.2 本项目**不能**声称的（实测精度）

> 本工程是**软件仿真**，不是计量设备。它没有接入毫米波雷达、激光雷达、RTK 或路侧感知硬件，
> 因此**不能**宣称"对真实道路实现了毫米级、毫秒级监测"。

真实系统若要做到毫米级定位与毫秒级时延，需要：路侧多传感器融合（LiDAR + 毫米波 + 视频）、
PTP/gPTP 时间同步、边缘计算单元（MEC）与确定性网络。这些属于**硬件与系统工程**范畴，
不在本仓库的代码边界内——这一点在 README 里写清楚，比含糊其辞更专业。

---

## 3. 快速开始

```bash
pip install -r requirements.txt          # numpy / matplotlib / torch / pytest
pip install -e .                         # 可选：安装 roadsafe 命令行

# 一键跑通：仿真 -> 训练 -> 评估 -> 报告
roadsafe all --out runs/demo

# 累积迭代：每轮仿真入库，数据越攒越多，模型在新场景上评估
roadsafe loop --out runs/loop --store data/store --iterations 4

# 只采集数据、不训练（用于慢慢攒数据集）
roadsafe collect --store data/store --duration 90 --seed 3001

# 真实数据：有 URL 时下载并校验；离线时生成合成参考轨迹（明确标注）
roadsafe fetch-data --out data/reference.npz

# 用参考轨迹标定 IDM
roadsafe calibrate --data data/reference.npz --out runs/demo/calibration.json

# 或分步执行
roadsafe simulate --out runs/demo --duration 120 --dt 0.01
roadsafe train    --run runs/demo --epochs 12
roadsafe evaluate --run runs/demo
roadsafe report   --run runs/demo
```

未安装为命令时，用 `python -m roadsafe.cli ...` 等价替代（需把 `src` 加入 `PYTHONPATH`）。

**高精度模式**（1 ms 步长，适合短时演示）：

```bash
roadsafe simulate --out runs/ms1 --duration 20 --dt 0.001
```

产物全部在 `runs/<name>/`：

```
trajectory.npz   逐帧轨迹（训练数据源，列名随文件保存）
trajectory.csv   轨迹的可读抽样版本
conflicts.csv    冲突事件清单（时间、车辆、TTC、净距、DRAC）
metrics.json     仿真宏观指标 + 安全指标
model.pt         训练好的 Transformer 权重
eval.json        模型与规则基线的对比结果
report.html      自包含可视化报告（图片 base64 内嵌，可直接分享）
```

---

## 4. 实验设置与结果

**场景**：双向 2 车道城市主干路，长 1000 m，限速 60 km/h；在 x = 300 m 处设
**四相位信号交叉口**——东西直行 22 s / 黄 3 s / 全红 2 s，东西受保护左转
8 s / 左转黄 3 s / 全红 2 s，南北直行 10 s / 黄 3 s / 全红 2 s，行人绿 12 s / 闪绿 3 s
（周期 70 s）；南北向引道各 200 m，左转车沿半径 7 m 的四分之一圆弧并入引道。
x = 520 m 处设**施工区**，双向各封闭内侧车道 180 m（东、西行封闭端分别建模，
车辆需提前换道）。车型比例 70% 小汽车、12% 货车、18% 电动自行车；驾驶员按
**状态机**运行（正常 / 分心 / 疲劳，后者带对数正态反应时间与感知延迟）。
交通需求：东西向每方向平均 5 s 一辆（约 720 veh/h/dir），南北向每方向平均 12 s 一辆。

**仿真**：150 s，步长 10 ms，共 15,000 步，随机种子固定。

| 指标 | 数值 |
| --- | --- |
| 平均车速 | 25.8 km/h |
| 通行能力 | 1,632 veh/h |
| 冲突事件（TTC < 1.5 s） | 66 起 |
| 冲突率 | 0.243 起 / veh·km |
| 最小 TTC | 1.01 s |
| 最小几何净距 | **0.610 m** |
| 碰撞事件 | **0** |
| 完成换道 | 14 次（五次多项式轨迹） |
| 驾驶员受损时间占比 | 8.31%（分心+疲劳） |
| 行人过街 | 8 人次 |
| 最小车-人 PET / PET 冲突 | 4.24 s / 0 次 |
| 最小交叉流向 PET / 冲突 | 9.07 s / **0 次** |
| 完成左转并离场 | 1 辆（受保护左转相位） |
| 南北向直行离场 | 22 辆 |

**风险预测**（输入 0.32 s 历史窗口，预测未来 2 s 是否出现 TTC < 3 s 的冲突；
模型含**全道路使用者**交互图注意力）：

| 指标 | 交互图 Transformer | 规则基线（当前 TTC） |
| --- | --- | --- |
| AUC | **0.909** | 0.726 |
| 准确率 | 0.806 | 0.821 |
| 精确率 | 0.526 | 0.608 |
| 召回率 | **0.815** | 0.428 |
| F1 | **0.639** | 0.503 |

样本 5,302 条，正样本占比 21.14%；模型参数 86,977，CPU 训练 12 轮约 90 s。

> 解读：规则基线只看当前 TTC，属于"已经在危险中"的事后判断；
> 交互图 Transformer 用 0.32 s 历史序列 + 半径 60 m 内所有道路使用者
> （对向车、交叉车、行人）的交互，做提前 2 s 的预警，
> AUC 从 0.726 提升到 0.909，召回率从 0.428 提升到 0.815。
> 预警系统宁可多报，不可漏报。
>
> 该表与训练同源（同一仿真的训练/验证划分），衡量的是**同场景拟合**；
> 真正反映**跨场景泛化**的是下一节的累积迭代结果。

### 4.1 累积数据迭代

`roadsafe loop` 会把每轮仿真结果**留存**到数据仓库，并不断累积训练：

| 轮次 | 训练样本 | 测试 AUC | 基线 AUC |
| --- | --- | --- | --- |
| 2 | 2,675 | 0.799 | 0.698 |
| 3 | 5,181 | **0.910** | 0.779 |
| 4 | 7,337 | 0.909 | 0.758 |

测试集永远来自当轮新仿真，未参与训练，因此衡量的是**跨场景泛化**。
三轮回测的 AUC 均显著高于规则基线；轮次 4 训练样本继续增加而 AUC 基本持平（0.909），
说明在当前容量下数据量已接近饱和，后续应提升场景多样性而非单纯堆数据。

> 仿真加入了**硬性非穿透约束**：离散积分或认知延迟若让车头间距小于车长，
> 后车会被投影回刚好接触的位置。因此几何碰撞恒为 0、最小净距 ≥ 0.05 m；
> 风险预警的目标事件由 TTC / PET 等"接近事故"指标承担，而不是依赖数值穿透。

![迭代曲线](docs/assets/iteration.png)


### 效果图

路网俯视图（某一高风险时刻，车辆按风险值着色）：

![路网俯视图](docs/assets/traffic.png)

全网风险随时间的演化：

![风险演化](docs/assets/risk.png)

模型与规则基线的 ROC 对比：

![ROC](docs/assets/roc.png)


### 期刊风格多面板图

`scripts/make_journal_figures.py` 从既有仿真产物直接生成两张 600 dpi、白底、
a–i 编号的多面板图（不重新仿真、不重新训练）：

- **Fig. 1**：走廊场景示意、五次多项式换道约束验证、信号下的速度/冲突时序、
  时空速度场、交互图快照、TTC 分布、ROC/PR、实体×时间风险热图、闭环泛化。
- **Fig. 2**：冲突的信号相位玫瑰图、速度–密度关系、IDM 标定一致性、
  多轮运行指标热图与归一化雷达图。

![Fig. 1](docs/figures/fig1.png)

![Fig. 2](docs/figures/fig2.png)

完整中英文图注、结果段落与"不声称"的局限说明见
[`docs/FIGURE_CAPTIONS.md`](docs/FIGURE_CAPTIONS.md)。图中数值全部来自
**合成仿真**，非实测交通数据。

```bash
python scripts/make_journal_figures.py
```


---

## 5. 目录结构

```
roadsafe-dt/
├── src/roadsafe/
│   ├── core.py            # Vec2 / OBB / 分离轴定理 / 微秒整数时钟
│   ├── config.py          # 仿真配置（JSON）
│   ├── network.py         # 车道、路网、南北直行路径与左转圆弧（v0.3）
│   ├── vehicle.py         # 车型参数、车辆状态、转向意图
│   ├── driver.py          # 驾驶员状态机 + 对数正态反应时间
│   ├── lane_change.py     # 五次多项式最小 jerk 换道轨迹（v0.3）
│   ├── intersection.py    # 四相位信号 + 行人过街 + 车-人/交叉 PET（v0.3）
│   ├── car_following.py   # IDM 跟驰 + MOBIL 换道
│   ├── engine.py          # 仿真主循环、发车、转向、记录、落盘
│   ├── safety.py          # TTC / DRAC / 风险合成 / OBB 碰撞 / 交叉检测
│   ├── dataset.py         # 轨迹 -> 滑动窗口 + 全使用者交互图（v0.3）
│   ├── store.py           # 仿真数据仓库（累积、可追溯）
│   ├── iterate.py         # 累积迭代闭环
│   ├── transformer.py     # 时空 Transformer + 跨车注意力
│   ├── train.py           # 训练、分层划分、AUC
│   ├── evaluate.py        # 模型 vs 规则基线
│   ├── calibration.py     # IDM 参数标定（Nelder–Mead）
│   ├── io_ngsim.py        # NGSIM / HighD 真实轨迹接口
│   ├── reference_data.py  # 合成参考轨迹（离线可复现，v0.3）
│   ├── fetch_real_data.py # 真实数据下载 + 离线回退（v0.3）
│   ├── report.py          # 图表与 HTML 报告
│   └── cli.py             # 命令行入口
├── configs/default.json
├── tests/                 # 50 个单元测试
├── runs/                  # 运行产物（已 gitignore）
├── pyproject.toml
└── requirements.txt
```

---

## 6. 与《Attention Is All You Need》的关系

模型结构严格对应原文的最小可用版本：

- **Scaled Dot-Product Attention**：由 `nn.MultiheadAttention` 实现，4 头、每头 16 维；
- **Positional Encoding**：正弦位置编码，保证时间顺序信息；
- **Encoder Layer**：Pre-LN 结构（`norm_first=True`），前馈维度 128，GELU 激活；
- **残差连接 + LayerNorm**：每层两个子层各接一次；
- **无 Decoder**：本任务是序列级二分类，只取编码器最后时刻的表示接分类头。

配置：`d_model=64, nhead=4, num_layers=2, d_ff=128`，约 8.7 万参数
（含交互图投影与跨车注意力，v0.1 为约 7 万）。

v0.3.0 在该编码器之后保留一层**跨车注意力**：以焦点车最后时刻的表示作为 query，
以半径 60 m 内 K 个道路使用者（对向车、交叉车、行人）的嵌入作为 key/value，
做一次 MultiheadAttention 再残差融合，实现轻量的 Graph-Attention 交互建模。

---

## 7. v0.3.0：四项边界的突破

| # | v0.2 的边界 | v0.3.0 做法 | 代码与验证 |
| --- | --- | --- | --- |
| 1 | 交叉口按"单点行人过街"建模，不是四相位十字交叉口，无左转相位与转向轨迹 | 信号扩展为**四相位**：东西直行 / 东西受保护左转 / 南北直行 / 行人；新增南北向直行引道与**四分之一圆弧左转轨迹**；左转车越过停止线后沿圆弧行驶，限速 `sqrt(a_lat_max/κ)`，末端**并入**南北引道 | `network.py`（StraightPath / TurnPath）、`intersection.py`、`engine._maybe_enter_turn/_merge_turn_exit`；`tests/test_intersection.py` |
| 2 | 换道横移用余弦缓动近似，未做基于曲率/横向加速度约束的最优轨迹规划 | 采用**五次多项式最小 jerk**剖面（起止横向速度、加速度为 0），解析求出横向加速度/jerk 峰值，并按 `a_lat_max`、`jerk_max`、最大航向角**反解换道时长**；曲率按 `κ = v|y''|/(v²+y'²)^{3/2}` 计算 | `lane_change.py`、`engine._begin/_advance_lane_change`；`tests/test_lane_change.py` |
| 3 | NGSIM/HighD 需用户自行下载，仓库只提供接口 | 新增 `fetch-data`：给定 URL 时下载并校验真实轨迹；**无网络/格式不符时自动回退**到按公开统计生成的**合成参考轨迹**（元数据标注 `synthetic-reference`），保证全链路离线可复现 | `fetch_real_data.py`、`reference_data.py`；`tests/test_reference_data.py` |
| 4 | 预测的交互图只含同向邻居，对向/交叉冲突仅由 PET 单独评价 | 轨迹记录扩展到**行人**（kind=3）与**转向/交叉车辆**；邻居提取改为**半径 60 m 内所有道路使用者**，特征改到焦点车航向坐标系（rel_x / rel_y / rel_vx / rel_vy / rel_dh / kind）；新增**交叉流向 PET** 与冲突区跨路径 OBB 检测 | `dataset._neighbor_arrays`、`intersection.ConflictZonePET`、`safety.check_crossing`；`tests/test_interaction.py` |

**仍存在的边界（如实说明）**

- 交叉口仍是**单个固定配时交叉口**，没有多交叉口路网、干线协调控制或感应/自适应信号；
- 南北向只建**直行引道**，没有右转专用车道、渠化岛与行人二次过街；
- 换道是**满足约束的最小 jerk 轨迹**，不是滚动时域 MPC 最优控制，也未考虑路面附着与侧风；
- 仓库附带的是**合成参考轨迹**（按公开统计生成，非实测）；真实 NGSIM / HighD 仍需用户下载并接受许可；
- 预测以**单车**为样本，行人与他车作为交互邻居输入，不做多智能体联合轨迹预测。

---

## 8. 参数标定与真实数据

### 8.1 IDM 标定

```bash
# 合成自检：用已知参数生成数据，验证标定器能复原（无需外部数据）
python -m roadsafe.cli calibrate

# 用仿真轨迹标定
python -m roadsafe.cli calibrate --run runs/v03 --out runs/v03/calibration.json

# 用真实轨迹（NGSIM CSV / HighD tracks CSV）标定
python -m roadsafe.cli calibrate --data path/to/ngsim.csv --out calib_real.json
```

标定采用 Nelder–Mead 单纯形法在参数对数空间搜索，再用坐标网格抛光；
目标函数为 IDM 预测加速度与观测加速度的 RMSE。

| 数据 | 初始 RMSE | 标定后 RMSE | 说明 |
| --- | --- | --- | --- |
| 合成自检（真值已知） | — | **0.050** | 参数复原相对误差 < 0.1% |
| 合成参考轨迹（40 车 × 40 s） | 2.164 | **0.220** | `fetch-data` 离线回退数据，非实测 |
| 本仓库 150 s 仿真轨迹 | 2.102 | **0.568** | 轨迹含信号/施工等 IDM 未建模约束，故残差偏大 |

> 合成自检证明标定器本身正确；仿真轨迹残差较大是模型结构差异，
> 而非优化失败——真实数据标定同样可用 `--data` 直接运行。

### 8.2 真实轨迹接口

```bash
# 有真实数据 URL 时下载并校验；无网络自动回退到合成参考轨迹
python -m roadsafe.cli fetch-data --out data/reference.npz --url <公开CSV地址>

# 用参考轨迹标定
python -m roadsafe.cli calibrate --data data/reference.npz --out calib_reference.json
```

也可在 Python 中直接调用真实轨迹接口：

```python
from roadsafe.io_ngsim import load_real_trajectory, to_trajectory, validate
from roadsafe.dataset import build_dataset

obs = load_real_trajectory("highd_01_tracks.csv")   # 或 NGSIM CSV
print(validate(obs))                                # 行数 / 车辆数 / 有效比例
arr, cols = to_trajectory(obs)                       # 统一轨迹格式
ds = build_dataset(arr, cols, window=32, horizon=200)
```

`fetch-data` 的输出 npz 带 `source` 字段：`downloaded` 表示真实下载成功，
`synthetic-reference` 表示离线回退。**只有前者才可作为实测数据引用。**

---

## 9. 后续路线

- [x] 引入交叉口与信号配时，补齐 PET / 冲突角指标
- [x] 用 HighD / NGSIM 真实轨迹标定 IDM 参数（接口、标定器与离线参考数据）
- [x] 车辆交互图 + Graph Attention，替代单车独立编码
- [x] 四相位十字交叉口、受保护左转与圆弧转向轨迹
- [x] 基于曲率/横向加速度/jerk 约束的最优换道轨迹
- [ ] 多交叉口路网与干线信号协调 / 感应控制
- [ ] 接入 SUMO/TraCI 做联合仿真对比
- [ ] 输出可交互的 Web 可视化（Three.js）

---

## 10. 许可

MIT License。欢迎提 Issue 与 PR。
