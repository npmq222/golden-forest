"""Causal building blocks. A trading day is one 17:00-17:00 New York block of 288 bars; the grid is complete, so row = day * 288 + k."""
import sys
from zoneinfo import ZoneInfo
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, "D:/Projects/golden-forest/golden-forest-extracted/src")
from goldenforest import feature_lab as L  # noqa: E402

FX = ["EURUSD", "USDJPY", "GBPUSD", "AUDUSD"]
AU = ["XAUUSD"]
US = ["USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD"]
IX = US + ["DEUIDXEUR"]
ALL = FX + AU + IX
K = 288


def ny(h, m=0):
    """k of the bar that ends at h:m New York."""
    return ((h * 60 + m - 1020) % 1440) // 5 - 1


class B:
    """Blocks: arrays days x 288 for one symbol at a time; the unfinished last day is padded with NaN."""

    def __init__(self, P):
        self.P, self.n = P, len(P.t)
        assert P.slot[0] == 0
        self.D = -(-self.n // K)
        self.c = {}
        # London minus New York clock (minutes) for every day
        lon, nyc = ZoneInfo("Europe/London"), ZoneInfo("America/New_York")
        off = []
        for d in range(self.D):
            u = datetime.fromtimestamp(P.t[min(d * K + 150, self.n - 1)] / 1e3, timezone.utc)
            off.append((u.astimezone(lon).utcoffset() - u.astimezone(nyc).utcoffset()).total_seconds() / 60)
        self.off = np.array(off).astype(int)

    def lon(self, h, m=0):
        """k of h:m London, by day."""
        return ((h * 60 + m - self.off - 1020) % 1440) // 5 - 1

    def _pad(self, x):
        o = np.full(self.D * K, np.nan)
        o[: self.n] = x
        return o.reshape(self.D, K)

    def __call__(self, sym):
        if sym not in self.c:
            P, j = self.P, self.P.s(sym)
            m = self._pad(P.mid(sym))
            hi, lo = self._pad(P.hi[:, j]), self._pad(P.lo[:, j])
            q = np.isfinite(m)
            hi, lo = np.where(np.isfinite(hi), hi, m), np.where(np.isfinite(lo), lo, m)
            sig = self._pad(P.sig[:, j])[:, 0]
            nb = q.sum(1)
            with np.errstate(all="ignore"):
                import warnings
                warnings.simplefilter("ignore")
                H, Lo = np.nanmax(hi, 1), np.nanmin(lo, 1)
            idx = np.where(q, np.arange(K), -1).max(1)
            C = np.where(idx >= 0, m[np.arange(self.D), np.maximum(idx, 0)], np.nan)
            ok = nb >= 60  # a real trading day
            self.c[sym] = dict(m=m, hi=hi, lo=lo, rv=self._pad(P.rv[:, j]), sig=sig, H=H, L=Lo, C=C, ok=ok, j=j, sym=sym)
        return self.c[sym]

    def prev(self, a, n=1, back=8):
        """days x n: values of the last n real days before each day (oldest first); NaN when there are fewer within `back`+n days."""
        ok, D = a["ok"], self.D
        good = np.flatnonzero(ok)
        pos = np.searchsorted(good, np.arange(D))  # number of real days before d
        o = np.full((D, n), -1)
        for r in range(n):
            q = pos - n + r
            o[:, r] = np.where(q >= 0, good[np.maximum(q, 0)], -1)
        o[(np.arange(D) - o[:, 0]) > back + n] = -1
        return o

    @staticmethod
    def take(x, p):
        return np.where(p >= 0, x[np.maximum(p, 0)], np.nan)


class Out:
    def __init__(self):
        self.i, self.s, self.v = [], [], []

    def add(self, i, s, v):
        self.i.append(int(i)); self.s.append(int(s)); self.v.append(float(v))

    def adds(self, i, s, v):
        self.i += list(np.asarray(i).astype(int)); self.s += [s] * len(i); self.v += list(np.asarray(v, float))

    def get(self, n, h):
        i, s, v = np.array(self.i, np.int64), np.array(self.s, np.int64), np.array(self.v, float)
        k = (i < n) & np.isfinite(v) & (v != 0)
        return i[k], s[k], v[k], h
