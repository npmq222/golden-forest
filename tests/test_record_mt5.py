"""The MT5 recorder and the sealed files, with a fake terminal and a throwaway key."""

import datetime as dt
import io
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

pytest.importorskip("msvcrt")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import record_mt5 as R  # noqa: E402

from goldenforest import vault  # noqa: E402

UTC = dt.timezone.utc
NOW = dt.datetime(2026, 12, 23, 14, 0, tzinfo=UTC)
DT = [("time", "i8"), ("bid", "f8"), ("ask", "f8"), ("time_msc", "i8")]


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    d = tmp_path_factory.mktemp("key")
    vault.keygen(d / "k.pem", d / "c.pem", ("-noenc",))
    return d / "k.pem", d / "c.pem"


class Fake:
    """Ticks every 10 minutes from Monday to Friday; the first answer for a day is cut short, as while history loads."""
    COPY_TICKS_ALL = -1

    def __init__(self, fail=()):
        self.asked, self.fail, self.selected = {}, set(fail), {"A"}

    def copy_ticks_range(self, s, a, b, flags):
        if s in self.fail:
            return None
        k = (s, a.date())
        self.asked[k] = self.asked.get(k, 0) + 1
        t = np.arange(int(a.timestamp()), int(b.timestamp()) + 1, 600)  # MT5 includes the end point
        if a.weekday() >= 5:
            t = t[:0]
        if self.asked[k] == 1:
            t = t[: len(t) // 2]
        x = np.zeros(len(t), DT)
        x["time"], x["time_msc"], x["bid"], x["ask"] = t, t * 1000, 12345.5, 12346.5
        return x

    def last_error(self):
        return (-1, "no data")

    def symbol_info(self, s):
        return SimpleNamespace(select=s in self.selected)

    def symbol_select(self, s, on):
        (self.selected.add if on else self.selected.discard)(s)
        return True


def test_vault_round_trip_and_tamper(pair, tmp_path):
    key, cert = pair
    data = bytes(range(256)) * 4000 + b"\r\n\x1a\n"
    f = tmp_path / "x.cms"
    vault.encrypt(data, f, cert)
    raw = f.read_bytes()
    assert data[:64] not in raw and vault.decrypt(f, key) == data
    f.write_bytes(raw[:5000] + bytes([raw[5000] ^ 1]) + raw[5001:])
    with pytest.raises(RuntimeError):
        vault.decrypt(f, key)
    with pytest.raises(FileExistsError):
        vault.keygen(key, cert)
    with pytest.raises(RuntimeError):
        vault.encrypt(data, tmp_path / "y.cms", tmp_path / "missing.pem")
    assert not list(tmp_path.glob("y.cms*"))


def test_finished_days_follow_new_york_close():
    s = dt.date(2026, 12, 21)
    assert R.finished_days(NOW, s)[-1] == dt.date(2026, 12, 22)
    assert R.finished_days(dt.datetime(2026, 12, 23, 22, 10, tzinfo=UTC), s)[-1] == dt.date(2026, 12, 22)  # not settled
    assert R.finished_days(dt.datetime(2026, 12, 23, 22, 20, tzinfo=UTC), s)[-1] == dt.date(2026, 12, 23)
    assert R.finished_days(dt.datetime(2027, 7, 1, 21, 20, tzinfo=UTC), s)[-1] == dt.date(2027, 7, 1)  # summer time
    assert R.finished_days(dt.datetime(2026, 12, 21, 12, tzinfo=UTC), s) == []


def test_sync_is_complete_sealed_and_resumes(pair, tmp_path):
    key, cert = pair
    m, start = Fake(fail=["BAD"]), dt.date(2026, 12, 12)  # a Saturday, old enough to be accepted as empty
    st = R.sync(m, ["A", "B", "BAD"], tmp_path, cert, NOW, start, pause=0)
    assert st["stored"] == 14 and st["empty"] == 8 and len(st["failed"]) == 11
    assert m.selected == {"A"}  # Market Watch as before
    rows = R.read_lines(tmp_path / "manifest.jsonl")
    assert all(r["rows"] == 144 and r["minutes"] == 144 and r["no_quote"] == 0 for r in rows if r["rows"])
    got = pl.read_parquet(io.BytesIO(vault.decrypt(tmp_path / "ticks/A/2026-12-22.parquet.cms", key)))
    assert got.height == 144 and got["bid"][0] == 12345.5
    assert got["time_msc"].max() < dt.datetime(2026, 12, 23, tzinfo=UTC).timestamp() * 1000
    text = (tmp_path / "manifest.jsonl").read_text()
    assert "12345" not in text and {r["day"] for r in rows if not r["rows"]} == {"2026-12-12", "2026-12-13"}
    again = R.sync(m, ["A", "B"], tmp_path, cert, NOW, start, pause=0)
    assert again["stored"] == 0 and again["empty"] == 4  # the recent weekend is asked again, nothing else


def test_no_order_function_and_no_price_in_clear():
    src = Path(R.__file__).read_text(encoding="utf-8")
    assert not re.search(r"order_(send|check|calc)|TRADE_ACTION|\.login\(", src)
    assert not [k for k in R.TERMS if re.search(r"bid|ask|last|price|tick_value|session", k)]
