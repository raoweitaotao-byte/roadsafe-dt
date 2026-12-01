"""真实数据获取（下载 + 离线回退，v0.3）。

有两种模式：

1. 指定 `url`：尝试下载公开轨迹 CSV（NGSIM / HighD 小样本），
   解析校验后转成统一轨迹格式；
2. 未指定或下载失败：回退到 `reference_data` 生成的**合成参考轨迹**，
   并在元数据中标注 `source = synthetic-reference`。

无论哪种模式，输出都是 `trajectory.npz` 风格的文件（data + columns + source），
可直接送入 `dataset.build_dataset` 与 `calibration.calibrate_idm`。
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from .io_ngsim import load_real_trajectory, to_trajectory, validate
from .reference_data import generate_reference_observations


def _try_download(url: str, dest: Path, timeout: float = 20.0) -> Optional[Path]:
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = resp.read()
        if not data:
            return None
        dest.write_bytes(data)
        return dest
    except Exception:
        return None


def fetch(
    out: str | Path,
    url: Optional[str] = None,
    timeout: float = 20.0,
    seed: int = 7,
) -> Dict[str, object]:
    """获取参考轨迹：优先下载，失败则生成合成参考数据。"""
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    source = "synthetic-reference"
    note = "按公开宏观统计生成的合成参考轨迹，非实测数据"
    arr = None
    cols = None

    if url:
        csv_path = out_path.with_name(out_path.stem + "_raw.csv")
        downloaded = _try_download(url, csv_path, timeout=timeout)
        if downloaded is not None:
            try:
                obs = load_real_trajectory(downloaded)
                stats = validate(obs)
                arr, cols = to_trajectory(obs)
                source = "downloaded"
                note = f"下载并解析成功：{stats}"
            except Exception as exc:  # 格式不符时安全回退
                note = f"下载文件解析失败，回退合成参考数据：{exc}"

    if arr is None:
        obs = generate_reference_observations(seed=seed)
        arr, cols = to_trajectory(obs)
        stats = validate(obs)

    np.savez_compressed(
        out_path,
        data=np.asarray(arr, dtype=np.float64),
        columns=np.array(cols),
        source=np.array(source),
        note=np.array(note, dtype=object),
    )
    return {
        "source": source,
        "note": note,
        "path": str(out_path),
        "rows": int(arr.shape[0]),
        "vehicles": int(len(np.unique(arr[:, 1]))),
        "columns": list(cols),
    }
