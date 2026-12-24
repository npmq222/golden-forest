"""
What the portfolio of T00021 scores on 2020-2024 without PRE_CPI, which failed on 2003-2011 and lost in 2012-2014. One run, one row in research/trials.jsonl.

    python scripts/run_trial_no_pre_cpi_oos.py

Same saved daily series and weightings as T00021, nothing refitted; stops unless T00021 is reproduced. Description for a decision by Quang: the script adopts nothing.
"""

import json
import sys

import numpy as np
import run_trial_no_btc_oos as T

A, ROOT = T.A, T.ROOT
ref = {r["id"]: r for r in map(json.loads, (ROOT / "research/trials.jsonl").read_text(encoding="utf-8").splitlines())}
if any(r["family"] == "PORT3_NO_PRE_CPI" for r in ref.values()):
    sys.exit("already scored")
z = np.load(ROOT / "data/derived/fixes_5sleeves_2017_2024.npz")
grid = z["dates"].astype("datetime64[D]").astype(object)
yr = np.array([d.year for d in grid])
w0 = yr >= 2019
m, warm, out = np.isin(yr[w0], A.OOS_YRS), yr[w0] <= 2019, {}
KEEP = [k for k in T.KEEP if k != "PRE_CPI_XAUUSD"]
for nm, fn in (("InvVol120d", lambda s: A._inv_vol_series(s, 120)), ("EW", lambda s: A._ew_2019_scaled(s, warm))):
    four, three = (fn([z[f"{k}__cfd_real"][w0] for k in names])[m] for names in (T.KEEP, KEEP))
    if abs(A._sharpe(four) - ref["T00021"]["folds"]["portfolio"][f"{nm}_cfd_real"]["sharpe"]) > 1e-6:
        sys.exit("T00021 not reproduced")
    out[nm] = A._summarize_daily(three, grid[w0][m], A.OOS_YRS) | {"minus_four_sleeves": T._paired(three, four)}
    print(f"{nm:10s} three {out[nm]['sharpe']:+.3f} four {A._sharpe(four):+.3f} CI95 {np.round(out[nm]['ci95_b5'], 2)} by year {[round(x, 2) for x in out[nm]['sh_by_year'].values()]}")
print("recorded", T.record("PORT3_NO_PRE_CPI", {"oos_window": "2020-01-01..2024-12-31", "search_space_size": 1, "sleeves": KEEP}, {"portfolio": out, "gate_pass": bool(max(o["sharpe"] for o in out.values()) > 2)},
                           note="T00021 without PRE_CPI after its failure on 2003-2011; for a decision, not adopted."))
