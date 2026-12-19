import datetime
import importlib.util
import lzma
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "fetch_dukascopy", Path(__file__).resolve().parents[1] / "scripts" / "fetch_dukascopy.py")
fd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fd)


def test_month_prefix_is_zero_based():
    assert fd.month_prefix("USA500IDXUSD", "2019-01") == "USA500IDXUSD/2019/00/"
    assert fd.month_prefix("USA500IDXUSD", "2024-12") == "USA500IDXUSD/2024/11/"


def test_months_inclusive():
    assert fd.months("2023-11", "2024-02") == ["2023-11", "2023-12", "2024-01", "2024-02"]


def test_decode_records():
    rec = np.array([(1500, 2701500, 2701000, 1.5, 2.5)], dtype=fd.DTYPE)
    df = fd.decode(lzma.compress(rec.tobytes(), format=lzma.FORMAT_ALONE), datetime.date(2019, 1, 2), 1000)
    t0 = int(datetime.datetime(2019, 1, 2, tzinfo=datetime.UTC).timestamp() * 1000)
    assert df.row(0) == (t0 + 1500, 2701.0, 2701.5, 2.5, 1.5)
    assert fd.decode(b"", datetime.date(2019, 1, 2), 1000).height == 0
