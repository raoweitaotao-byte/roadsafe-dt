# RoadSafe-DT · 道路安全数字孪生

> 高精度微观交通仿真 + 交通安全风险评价 + Transformer 风险预测

一个可完整复现的教学 / 研究型工程：在**双向多车道路段**上以**微秒时钟、毫秒步长**推进微观交通仿真，
用**安全替代指标（TTC / DRAC / THW）**与**几何碰撞检测**量化风险，再用一个**时空 Transformer**
从车辆历史状态中预测未来 2 秒内是否会发生高风险事件。

```text
交通需求建模 ──► 微观仿真引擎 ──► 安全评价 ──► Transformer 预测 ──► 可视化报告
              (IDM + MOBIL)      (TTC/DRAC/OBB)   (自注意力编码器)   (HTML + PNG)
```

---

## 1. 这个项目解决什么问题

交通安全分析长期面临一个矛盾：**真实事故是小样本、高成本、不可复现的**。
工程上通行的做法是先构造**交通冲突（Traffic Conflict）**这一"接近事故"的代理指标，
再在仿真中大量生成冲突样本，从而在**不制造真实事故**的前提下评估风险。

本项目把这条链路做完整：

| 环节 | 做法 | 产出 |
| --- | --- | --- |
| 交通流生成 | IDM 跟驰 + MOBIL 换道 + 异构车型（小汽车 / 货车 / 电动自行车） | 逐帧车辆轨迹 |
| 风险量化 | TTC、DRAC、THW、风险合成函数 | 每车每帧风险值 [0,1] |
| 几何校验 | OBB + 分离轴定理 + 连续碰撞检测 | 毫米级最小净距、碰撞事件 |
| 风险预测 | 时空 Transformer（自注意力） | 未来 2 s 高风险概率 |
| 结果交付 | 俯视图 / 风险曲线 / ROC / HTML 报告 | 可直接展示的成果 |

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

# 或分步执行
roadsafe simulate --out runs/demo --duration 120 --dt 0.01
roadsafe train    --run runs/demo --epochs 14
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

**场景**：双向 2 车道城市主干路，长 1000 m，限速 60 km/h；车型比例 70% 小汽车、12% 货车、18% 电动自行车；
发车间隔约 2.4 s；随机种子固定，结果可复现。

**仿真**：120 s，步长 10 ms，共 12,000 步。

| 指标 | 数值 |
| --- | --- |
| 平均车速 | 36.0 km/h |
| 通行能力 | 2,550 veh/h |
| 冲突事件（TTC < 1.5 s） | 59 起 |
| 冲突率 | 0.174 起 / veh·km |
| 最小几何净距 | **99.4 mm** |
| 碰撞事件 | **0** |

**风险预测**（窗口 0.32 s，预测未来 2 s 是否高风险）：

| 指标 | 时空 Transformer | 规则基线（TTC 阈值） |
| --- | --- | --- |
| AUC | **0.721** | 0.619 |
| 精确率 | 0.207 | 0.247 |
| 召回率 | **0.724** | 0.244 |
| F1 | **0.317** | 0.245 |

模型参数 69,761，CPU 训练 14 轮约 91 s。

> 解读：规则基线只能"事后反应"——它看到的 TTC 已经很小了；
> Transformer 用 0.32 s 的历史序列做**提前 2 s** 的预警，AUC 提升约 0.10，
> 召回率从 0.244 提升到 0.724，代价是精确率下降。这正是**预警系统**该有的取舍：
> 宁可多报，不可漏报。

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
│   ├── vehicle.py         # 车型参数与车辆状态
│   ├── car_following.py   # IDM 跟驰 + MOBIL 换道
│   ├── engine.py          # 仿真主循环、发车、记录、落盘
│   ├── safety.py          # TTC / DRAC / 风险合成 / 连续碰撞检测
│   ├── dataset.py         # 轨迹 -> 滑动窗口样本
│   ├── transformer.py     # 时空 Transformer 编码器
│   ├── train.py           # 训练、分层划分、AUC
│   ├── evaluate.py        # 模型 vs 规则基线
│   ├── report.py          # 图表与 HTML 报告
│   └── cli.py             # 命令行入口
├── configs/default.json
├── tests/                 # 18 个单元测试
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

配置：`d_model=64, nhead=4, num_layers=2, d_ff=128`，约 7 万参数。

---

## 7. 已知局限

1. **路网是直线段**，未包含交叉口、行人过街与信号控制，因此没有计算 PET 等交叉冲突指标；
2. **换道是简化 MOBIL**：换道瞬间即切换车道归属，横向位移用 3.5 s 线性过渡近似，不是完整的两自由度轨迹规划；
3. **跟驰只有 IDM**，未与真实轨迹数据标定，参数取经典文献值；
4. **风险标签来自仿真自身**，属于"自洽闭环"，尚未用真实事故数据（如 HighD / NGSIM / 上海自然驾驶）验证；
5. 预测任务目前是**单车序列**，没有显式建模车辆间的交互图（下一步可引入 Graph Attention）。

---

## 8. 后续路线

- [ ] 引入交叉口与信号配时，补齐 PET / 冲突角指标
- [ ] 用 HighD / NGSIM 真实轨迹标定 IDM 参数
- [ ] 车辆交互图 + Graph Attention，替代单车独立编码
- [ ] 接入 SUMO/TraCI 做联合仿真对比
- [ ] 输出可交互的 Web 可视化（Three.js）

---

## 9. 许可

MIT License。欢迎提 Issue 与 PR。
