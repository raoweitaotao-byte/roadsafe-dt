import csv

import numpy as np

from roadsafe.io_ngsim import (
    UNIFIED_COLUMNS,
    load_ngsim,
    to_trajectory,
    validate,
)


def _write_ngsim(path):
    header = [
        "Global_Time", "Vehicle_ID", "Frame_ID", "Local_X", "Local_Y",
        "v_Vel", "v_Acc", "Lane_ID", "Preceding", "Space_Headway",
    ]
    rows = [
        [0, 1, 1, 6.0, 50.0, 50.0, 0.0, 1, 0, 0],
        [0, 2, 1, 6.0, 70.0, 45.0, 0.0, 1, 1, 20.0],
        [100, 1, 2, 6.0, 55.0, 50.0, 0.0, 1, 0, 0],
        [100, 2, 2, 6.0, 74.5, 45.0, -1.0, 1, 1, 19.5],
    ]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def test_load_ngsim_and_convert(tmp_path):
    p = tmp_path / "ngsim_sample.csv"
    _write_ngsim(p)
    obs = load_ngsim(p)
    stats = validate(obs)
    assert stats["rows"] == 4
    assert stats["vehicles"] == 2
    # 英尺/秒已换算为米/秒
    assert np.all(obs["v"] < 20.0)

    arr, cols = to_trajectory(obs)
    assert cols == UNIFIED_COLUMNS
    assert arr.shape == (4, len(cols))
    assert np.all(np.isfinite(arr))
    ci = {c: i for i, c in enumerate(cols)}
    assert np.all(arr[:, ci["gap"]] > 0)
