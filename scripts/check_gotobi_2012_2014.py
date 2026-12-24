"""
The Gotobi sleeve on the years before it was found: short USDJPY 09:55 -> 15:00 Tokyo on Gotobi days, 2012-2014.

    python scripts/check_gotobi_2012_2014.py --check   2015-2019 and 2020-2024 only, against the known +2.9 and +3.2 bp of the tick version
    python scripts/check_gotobi_2012_2014.py --run     2012-2014, once, one line in research/dev_ledger.jsonl

The sleeve was found on 2015-2019 and confirmed on 2020-2024. Same day rule as the sleeve, no financing (closed the same day), spread and 0.25 bp a side;
quotes one minute after each decision, 5-minute panel. p: share of 5000 draws of as many other weekdays of the period, same weekday mix, with a mean
net return / daily volatility as high.
Reading, fixed before the run (as in explore_pre_event_breadth_2012_2024.py): a good sign when mean net > 0 bp with p < 0.10. It changes nothing by itself.
Not quite unseen: the hunt of 2026-12-23 shorted USDJPY over about the same hours on all days of 2012-2016, and left the Gotobi days out on purpose.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from audit_gotobi_fixing_2015_2024 import _is_gotobi_jst  # noqa: E402

from goldenforest import feature_lab as L  # noqa: E402
from goldenforest.validate import log_dev  # noqa: E402


def score(P: L.Panel, a: int, b: int) -> dict:
    j = P.s("USDJPY")
    days = np.arange(np.datetime64(f"{a}-01-01"), np.datetime64(f"{b + 1}-01-01"))
    wd = (days.astype(int) + 3) % 7
    days, wd = days[wd < 5], wd[wd < 5]
    t0 = days.astype("datetime64[ms]").astype(np.int64) + 55 * 60_000  # 09:55 Tokyo, no clock changes there
    i, k = np.searchsorted(P.t, t0), np.searchsorted(P.t, t0 + 305 * 60_000)
    assert k.max() < len(P.t)
    ok = (P.t[i] == t0) & (P.t[k] == t0 + 305 * 60_000)
    q = {f: P.f[f][:, j].astype(float) for f in ("bid1", "ask1", "sig")}
    net = np.where(ok, (q["bid1"][i] - q["ask1"][k]) / q["bid1"][i] - 2 * L.COMMISSION_BP["fx"] / 1e4, np.nan)
    z = net / q["sig"][i]
    g = np.array([_is_gotobi_jst(d) for d in days.astype(object)])
    f = np.isfinite(z)
    e, rng, null = g & f, np.random.default_rng(0), np.zeros(5000)
    for w in range(5):
        pool, c = z[~g & f & (wd == w)], int((e & (wd == w)).sum())
        null += np.array([rng.choice(pool, c, replace=False).sum() for _ in range(5000)]) if c <= len(pool) else np.array([rng.choice(pool, c).sum() for _ in range(5000)])
    y = days.astype("datetime64[Y]").astype(int) + 1970
    x = np.where(e, np.nan_to_num(z), 0)
    return {"n": int(e.sum()), "of": int(g.sum()), "net_bp": 1e4 * net[e].mean(), "other_days_bp": 1e4 * net[~g & f].mean(), "win": np.mean(net[e] > 0), "t": z[e].mean() / z[e].std(ddof=1) * e.sum() ** 0.5,
            "sharpe": x.mean() / x.std(ddof=1) * 252**0.5, "p": (1 + np.sum(null >= z[e].sum())) / 5001, "years": {int(v): round(1e4 * net[e & (y == v)].mean(), 1) for v in np.unique(y)}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--run", action="store_true")
    a = ap.parse_args()
    P = L.load(ROOT / "data/derived/feature_lab_2011_2024")
    for x, y in (((2015, 2019), (2020, 2024)) if a.check else ()) + (((2012, 2014),) if a.run else ()):
        s = {k: round(float(v), 3) if isinstance(v, float) else v for k, v in score(P, x, y).items()}
        print(x, y, s)
        if x == 2012:
            log_dev("gotobi before its discovery years", "scripts/check_gotobi_2012_2014.py", 1, "2012-2014", str(s))
