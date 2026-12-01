# RoadSafe-DT · 道路安全数字孪生

> 高精度微观交通仿真 + 交通安全风险评价 + Transformer 风险预测

一个可完整复现的教学 / 研究型工程：在**双向多车道路段**上以**微秒时钟、毫秒步长**推进微观交通仿真，
用**安全替代指标（TTC / DRAC / THW）**与**几何碰撞检测**量化风险，再用一个**时空 Transformer**
从车辆历史状态中预测未来 2 秒内是否会发生高风险事件。

```text
交通需求建模 ──► 微观仿真引擎 ──► 安全评价 ──► 交互图 Transformer ──► 可视化报告
              (IDM+状态机)      (TTC/DRAC/OBB/PET)   (自注意力+跨车注意力)   (HTML + PNG)
```

> **v0.2.0**：在 v0.1 的基础上，逐项突破了原「已知局限」——
> 连续两自由度换道、信号交叉口与行人过街、PET 指标、
> 驾驶员状态机与反应时间、交互图注意力预测、IDM 标定与真实轨迹接口。

---

## 1. 这个项目解决什么问题

交通安全分析长期面临一个矛盾：**真实事故是小样本、高成本、不可复现的**。
工程上通行的做法是先构造**交通冲突（Traffic Conflict）**这一"接近事故"的代理指标，
再在仿真中大量生成冲突样本，从而在**不制造真实事故**的前提下评估风险。

本项目把这条链路做完整：

| 环节 | 做法 | 产出 |
| --- | --- | --- |
| 交通流生成 | IDM 跟驰 + MOBIL 换道 + 异构车型（小汽车 / 货车 / 电动自行车） | 逐帧车辆轨迹 |
| 换道轨迹 | 余弦缓动的**两自由度**横向位移 + 航向角 + 双车道跟驰约束 | 连续换道轨迹 |
| 交叉口 | 信号控制（绿/黄/全红/行人相位）+ 行人过街（VRU） | 车-人冲突场景 |
| 驾驶员 | 状态机（正常/分心/疲劳）+ 对数正态反应时间 | 认知层面的风险诱因 |
| 场景扰动 | 施工区强制换道 + 驾驶员分心/疲劳 | 高密度冲突样本 |
| 风险量化 | TTC、DRAC、THW、**PET**、风险合成函数 | 每车每帧风险值 [0,1] |
| 几何校验 | OBB + 分离轴定理 + 连续碰撞检测 | 毫米级最小净距、碰撞事件 |
| 风险预测 | 时空 Transformer + **交互图跨车注意力** | 未来 2 s 冲突概率 |
| 参数标定 | Nelder–Mead 拟合 IDM + NGSIM/HighD 接口 | 可复现的标定结果 |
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

**场景**：双向 2 车道城市主干路，长 1000 m，限速 60 km/h；在 x = 520 m 处设**施工区**，
封闭每个方向最内侧车道 180 m，车辆需提前换道；在 x = 300 m 处设**信号控制人行横道**
（绿 18 s / 黄 3 s / 全红 2 s / 行人绿 12 s / 闪绿 5 s），行人按泊松到达横穿；
车型比例 70% 小汽车、12% 货车、18% 电动自行车；驾驶员按**状态机**运行
（正常 / 分心 / 疲劳，后者带对数正态反应时间与感知延迟）。

**仿真**：120 s，步长 10 ms，共 12,000 步，随机种子固定。

| 指标 | 数值 |
| --- | --- |
| 平均车速 | 30.4 km/h |
| 通行能力 | 1,590 veh/h |
| 冲突事件（TTC < 1.5 s） | 28 起 |
| 冲突率 | 0.132 起 / veh·km |
| 最小 TTC | 1.10 s |
| 最小几何净距 | **0.053 m** |
| 碰撞事件 | **0** |
| 完成换道 | 25 次（两自由度轨迹） |
| 驾驶员受损时间占比 | 4.75%（分心+疲劳） |
| 行人过街 | 22 人次 |
| 最小 PET / PET 冲突 | 2.87 s / 1 次 |

**风险预测**（输入 0.32 s 历史窗口，预测未来 2 s 是否出现 TTC < 3 s 的冲突；
模型含交互图跨车注意力）：

| 指标 | 交互图 Transformer | 规则基线（当前 TTC） |
| --- | --- | --- |
| AUC | **0.921** | 0.658 |
| 准确率 | 0.796 | 0.838 |
| 精确率 | 0.364 | 0.341 |
| 召回率 | **0.897** | 0.346 |
| F1 | **0.518** | 0.344 |

样本 5,104 条，正样本占比 12.23%；模型参数 86,849，CPU 训练 12 轮约 80 s。

> 解读：规则基线只看当前 TTC，属于"已经在危险中"的事后判断；
> 交互图 Transformer 用 0.32 s 历史序列 + 周围车辆交互，做提前 2 s 的预警，
> AUC 从 0.658 提升到 0.921，召回率从 0.346 提升到 0.897。预警系统宁可多报，不可漏报。
>
> 该表与训练同源（同一仿真的训练/验证划分），衡量的是**同场景拟合**；
> 真正反映**跨场景泛化**的是下一节的累积迭代结果。

### 4.1 累积数据迭代

`roadsafe loop` 会把每轮仿真结果**留存**到数据仓库，并不断累积训练：

| 轮次 | 训练样本 | 测试 AUC | 基线 AUC |
| --- | --- | --- | --- |
| 2 | 5,104 | 0.733 | 0.606 |
| 3 | 10,331 | **0.811** | 0.656 |
| 4 | 15,989 | 0.725 | 0.658 |

测试集永远来自当轮新仿真，未参与训练，因此衡量的是**跨场景泛化**。
三轮回测的 AUC 均显著高于规则基线；轮次 4 因该场景冲突密度更高、
仅训练 6 轮而略回落（0.725），说明累积数据并非"越多必然越好"，
场景难度与训练轮次同样重要。

> 不同随机种子下，驾驶员分心/疲劳会导致 0～3 起真实几何碰撞
> （最小净距出现负值），这正是风险模型要提前预警的目标事件。

![迭代曲线](docs/assets/iteration.png)


### 效果图

路网俯视图（某一高风险时刻，车辆按风险值着色）：

![路网俯视图](docs/assets/traffic.png)

全网风险随时间的演化：

![风险演化](docs/assets/risk.png)

模型与规则基线的 ROC 对比：

![ROC](docs/assets/roc.png)


---

## 5. 目录结构

```
roadsafe-dt/
├── src/roadsafe/
│   ├── core.py            # Vec2 / OBB / 分离轴定理 / 微秒整数时钟
│   ├── config.py          # 仿真配置（JSON）
│   ├── network.py         # 车道与路网
│   ├── vehicle.py         # 车型参数、车辆状态、连续换道字段
│   ├── driver.py          # 驾驶员状态机 + 对数正态反应时间（v0.2）
│   ├── intersection.py    # 信号控制 + 行人过街 + PET 指标（v0.2）
│   ├── car_following.py   # IDM 跟驰 + MOBIL 换道
│   ├── engine.py          # 仿真主循环、发车、记录、落盘
│   ├── safety.py          # TTC / DRAC / 风险合成 / 连续碰撞检测
│   ├── dataset.py         # 轨迹 -> 滑动窗口样本 + 交互图邻居特征
│   ├── store.py           # 仿真数据仓库（累积、可追溯）
│   ├── iterate.py         # 累积迭代闭环
│   ├── transformer.py     # 时空 Transformer + 跨车注意力
│   ├── train.py           # 训练、分层划分、AUC
│   ├── evaluate.py        # 模型 vs 规则基线
│   ├── calibration.py     # IDM 参数标定（Nelder–Mead，v0.2）
│   ├── io_ngsim.py        # NGSIM / HighD 真实轨迹接口（v0.2）
│   ├── report.py          # 图表与 HTML 报告
│   └── cli.py             # 命令行入口
├── configs/default.json
├── tests/                 # 38 个单元测试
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

v0.2.0 在该编码器之后增加一层**跨车注意力**：以焦点车最后时刻的表示作为 query，
以 K 个同向邻居的嵌入作为 key/value，做一次 MultiheadAttention 再残差融合，
实现轻量的 Graph-Attention 交互建模。

---

## 7. v0.2.0：六项已知局限的突破

| # | v0.1 局限 | v0.2.0 做法 | 代码与验证 |
| --- | --- | --- | --- |
| 1 | 只有直线段 + 施工区，无交叉口/行人/信号，无 PET | x=300 m 增设**信号控制人行横道**：绿/黄/全红/行人相位；VRU 泊松到达横穿；按**车道冲突点**计算 PET | `intersection.py`；`tests/test_intersection.py` |
| 2 | 换道瞬时切换 + 线性横移，非两自由度 | `lane_from/lane_to` + **余弦缓动**横向轨迹 + 解析横向速度/航向角；换道期间同时受源/目标车道前车约束；OBB 按航向倾斜检测横向冲突 | `engine._begin/_advance_lane_change`；`vehicle.obb` |
| 3 | IDM 未标定，参数取文献值 | `calibration.py`：**Nelder–Mead + 坐标抛光**；合成数据可复原到 0.1% 以内；支持仿真轨迹与真实数据 | `tests/test_calibration.py` |
| 4 | 标签自洽，未接真实数据 | `io_ngsim.py`：NGSIM / HighD 字段映射、单位换算、统一轨迹；可送入 `build_dataset` 与 `calibrate_idm`。**数据不随仓库分发** | `tests/test_io_ngsim.py` |
| 5 | 单车序列，无交互图 | 每样本提取最近 K 个同向邻居（相对纵向/横向/速度差/车型）+ mask；Transformer 增加**跨车注意力** | `dataset.py`、`transformer.py`；`tests/test_interaction.py` |
| 6 | 分心为泊松外生急刹 | 驾驶员**三状态机**（正常/分心/疲劳）+ 对数正态反应时间 + 感知延迟；应急反射兜底 | `driver.py`；`tests/test_driver.py` |

**仍存在的边界（如实说明）**

- 交叉口按"单点行人过街"建模，不是完整四相位十字交叉口，未建左转专用相位与转向轨迹；
- 换道横移用缓动曲线近似，未做基于曲率/横向加速度约束的最优轨迹规划；
- NGSIM / HighD 需用户自行下载，仓库只提供读取、校验与转换接口；
- 预测任务的交互图只含**同向邻居**；对向/交叉冲突由 PET 指标单独评价。

---

## 8. 参数标定与真实数据

### 8.1 IDM 标定

```bash
# 合成自检：用已知参数生成数据，验证标定器能复原（无需外部数据）
python -m roadsafe.cli calibrate

# 用仿真轨迹标定
python -m roadsafe.cli calibrate --run runs/v02 --out runs/v02/calibration.json

# 用真实轨迹（NGSIM CSV / HighD tracks CSV）标定
python -m roadsafe.cli calibrate --data path/to/ngsim.csv --out calib_real.json
```

标定采用 Nelder–Mead 单纯形法在参数对数空间搜索，再用坐标网格抛光；
目标函数为 IDM 预测加速度与观测加速度的 RMSE。

| 数据 | 初始 RMSE | 标定后 RMSE | 说明 |
| --- | --- | --- | --- |
| 合成数据（真值已知） | — | **0.050** | 参数复原相对误差 < 0.1% |
| 本仓库 120 s 仿真轨迹 | 2.061 | **0.543** | 轨迹含信号/施工等 IDM 未建模约束，故残差偏大 |

> 合成自检证明标定器本身正确；仿真轨迹残差较大是模型结构差异，
> 而非优化失败——真实数据标定同样可用 `--data` 直接运行。

### 8.2 真实轨迹接口

```python
from roadsafe.io_ngsim import load_real_trajectory, to_trajectory, validate
from roadsafe.dataset import build_dataset

obs = load_real_trajectory("highd_01_tracks.csv")   # 或 NGSIM CSV
print(validate(obs))                                # 行数 / 车辆数 / 有效比例
arr, cols = to_trajectory(obs)                       # 统一轨迹格式
ds = build_dataset(arr, cols, window=32, horizon=200)
```

> 受数据许可限制，仓库**不包含任何真实数据集**。请从官方渠道下载：
> NGSIM（data.transportation.gov）、HighD（highd-dataset.com）。

---

## 9. 后续路线

- [x] 引入交叉口与信号配时，补齐 PET / 冲突角指标
- [x] 用 HighD / NGSIM 真实轨迹标定 IDM 参数（接口与标定器）
- [x] 车辆交互图 + Graph Attention，替代单车独立编码
- [ ] 完整四相位十字交叉口与转向轨迹
- [ ] 接入 SUMO/TraCI 做联合仿真对比
- [ ] 输出可交互的 Web 可视化（Three.js）

---

## 10. 许可

MIT License。欢迎提 Issue 与 PR。
