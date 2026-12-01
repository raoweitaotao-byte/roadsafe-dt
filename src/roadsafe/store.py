"""仿真数据仓库。

每次仿真产生的轨迹都会被**留存**下来，而不是用完即弃：
    - 轨迹以 npz 落盘（压缩二进制，体积小、加载快）；
    - 元数据写入 `manifest.json`（种子、时长、步长、宏观指标）；
    - 后续训练可以从仓库中**累积读取全部历史数据**，
      实现"跑得越多、数据越多、模型越稳"的迭代闭环。

这也是本工程与一次性脚本的核心区别：
数据是可回收、可追溯、可增量使用的资产。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np

from .dataset import FEATURES, NEIGHBOR_FEATURES, Dataset, build_dataset


@dataclass
class RunRecord:
    name: str
    file: str
    seed: int
    duration: float
    dt: float
    created: str
    metrics: Dict = field(default_factory=dict)


class DatasetStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / "manifest.json"
        self.records: List[RunRecord] = self._load_manifest()

    # ------------------------------------------------------------ 元数据
    def _load_manifest(self) -> List[RunRecord]:
        if not self.manifest_path.exists():
            return []
        raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return [RunRecord(**item) for item in raw]

    def _save_manifest(self) -> None:
        self.manifest_path.write_text(
            json.dumps([asdict(r) for r in self.records], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    # ------------------------------------------------------------ 写入
    def add_run(
        self,
        trajectory: np.ndarray,
        columns: List[str],
        seed: int,
        duration: float,
        dt: float,
        metrics: Dict,
    ) -> RunRecord:
        name = f"run_{len(self.records) + 1:04d}"
        file = f"{name}.npz"
        np.savez_compressed(
            self.root / file,
            data=trajectory.astype(np.float64),
            columns=np.array(columns),
        )
        rec = RunRecord(
            name=name,
            file=file,
            seed=seed,
            duration=duration,
            dt=dt,
            created=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            metrics=metrics,
        )
        self.records.append(rec)
        self._save_manifest()
        return rec

    # ------------------------------------------------------------ 读取
    def load(self, rec: RunRecord) -> tuple:
        z = np.load(self.root / rec.file)
        return z["data"], [str(c) for c in z["columns"]]

    def total_rows(self) -> int:
        return int(sum(r.metrics.get("steps", 0) for r in self.records))

    def __len__(self) -> int:
        return len(self.records)

    def summary(self) -> str:
        return (
            f"数据仓库 {self.root}：{len(self.records)} 次仿真，"
            f"累计 {self.total_rows()} 步"
        )


def build_dataset_from_store(
    store: DatasetStore,
    records: List[RunRecord],
    window: int = 32,
    horizon: int = 200,
    stride: int = 10,
    label_ttc: float = 3.0,
    risk_threshold: float = 0.99,
    neighbor_k: int = 4,
) -> Dataset:
    """把多次仿真的轨迹合并成一个训练集。

    注意：不同仿真的 vid 会重复，因此**逐次构建再拼接**，
    绝不能先把数组拼起来再按 vid 分组（那会把两次仿真的车串成一条序列）。
    """
    Xs, ys, Xns, masks = [], [], [], []
    for rec in records:
        arr, cols = store.load(rec)
        ds = build_dataset(
            arr, cols,
            window=window, horizon=horizon,
            stride=stride, label_ttc=label_ttc, risk_threshold=risk_threshold,
            neighbor_k=neighbor_k,
        )
        if len(ds):
            Xs.append(ds.X)
            ys.append(ds.y)
            if ds.Xn is not None:
                Xns.append(ds.Xn)
                masks.append(ds.Xn_mask)

    if not Xs:
        return Dataset(
            X=np.zeros((0, window, len(FEATURES)), dtype=np.float32),
            y=np.zeros((0,), dtype=np.float32),
            window=window,
            feature_names=FEATURES,
            Xn=np.zeros((0, neighbor_k, len(NEIGHBOR_FEATURES)), dtype=np.float32),
            Xn_mask=np.zeros((0, neighbor_k), dtype=np.float32),
            neighbor_k=neighbor_k,
        )
    return Dataset(
        X=np.concatenate(Xs).astype(np.float32),
        y=np.concatenate(ys).astype(np.float32),
        window=window,
        feature_names=FEATURES,
        Xn=np.concatenate(Xns).astype(np.float32) if Xns else None,
        Xn_mask=np.concatenate(masks).astype(np.float32) if masks else None,
        neighbor_k=neighbor_k,
    )
