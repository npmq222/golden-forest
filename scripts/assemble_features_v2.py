#!/usr/bin/env python3
"""
Assemble `data/derived/features_v2_2015_2019.parquet` (2015-2019 ONLY; refuses >= 2020):
  base bug-fixed `features_2015_2019.parquet` (276 features)
  + `tick_features_2015_2019.parquet` (35 tick features, left-joined on 6 raw-tick symbols)
  + 20 Tier-1/Tier-2 composite factors + cal_eom_signed_flow / cal_eoq_signed_flow (`goldenforest.factors`)

Also screens the 22 newly added factor columns (IC on y_raw_slot and y_cont_slot, 5-year sign stability,
US_indices vs FX_gold) and reports max |Spearman rho| against the base 276 features.
"""

from __future__ import annotations

import datetime
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from goldenforest.factors import attach_composite_factors  # noqa: E402
from goldenforest.features import feature_columns  # noqa: E402
from screen_features_2015_2019 import spearman_ic  # noqa: E402

KEYS = ["symbol", "family", "event_name", "T", "dec_ms"]
US_IDX = ["USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD"]
FX_GOLD = ["EURUSD", "USDJPY", "XAUUSD"]


def main() -> None:
    t0 = time.perf_counter()
    base = pl.read_parquet(ROOT / "data" / "derived" / "features_2015_2019.parquet")
    assert int(base["year"].max()) <= 2019, "refused: >= 2020 row detected"
    base_feats = set(feature_columns(base))

    tk = pl.read_parquet(ROOT / "data" / "derived" / "tick_features_2015_2019.parquet")
    df = base.join(tk, on=KEYS, how="left")
    print(f"Joined base + tick: {df.height:,} rows x {df.width} cols", flush=True)

    df = attach_composite_factors(
        df,
        first=datetime.date(2015, 1, 1),
        last=datetime.date(2019, 12, 31),
        d_min=5,
        root=ROOT,
    )
    out_path = ROOT / "data" / "derived" / "features_v2_2015_2019.parquet"
    df.write_parquet(out_path, compression="zstd")
    all_feats = feature_columns(df)
    new_cols = [c for c in all_feats if c not in base_feats and c not in tk.columns]
    print(f"Saved {out_path}: {df.height:,} rows x {df.width} cols ({len(all_feats)} features, {len(new_cols)} new composites) in {time.perf_counter() - t0:.1f}s", flush=True)

    # Check null shares & max |rho| vs base features
    print("\n=== New composite factors: null share & max |rho| vs base ===")
    base_sample = df.sample(n=min(15000, df.height), seed=0) if df.height > 15000 else df
    base_list = sorted(base_feats)
    for c in sorted(new_cols):
        null_sh = df[c].null_count() / df.height
        xc = base_sample[c].to_numpy().astype(np.float64)
        max_r, max_f = 0.0, ""
        if np.isfinite(xc).sum() >= 300:
            for b in base_list:
                r, _ = spearman_ic(xc, base_sample[b].to_numpy().astype(np.float64), min_n=300)
                if np.isfinite(r) and abs(r) > max_r:
                    max_r, max_f = abs(r), b
        print(f"  {c:26s} null={null_sh:.3f} max|rho|={max_r:.3f} ({max_f})")

    # Screen ICs of new composites on y_cont_slot (US_indices vs FX_gold vs ALL)
    for grp_name, flt in [
        ("ALL | C_us_open", pl.col("family") == "C_us_open"),
        ("US_IDX | C_us_open", (pl.col("family") == "C_us_open") & pl.col("symbol").is_in(US_IDX)),
        ("FX_GOLD | C_us_open", (pl.col("family") == "C_us_open") & pl.col("symbol").is_in(FX_GOLD)),
        ("ALL | A_all", pl.col("family").str.starts_with("A_")),
        ("ALL | B_shock", pl.col("family") == "B_shock"),
    ]:
        sub = df.filter(flt & pl.col("y_cont_slot").is_not_null() & pl.col("y_cont_slot").is_finite())
        y = sub["y_cont_slot"].to_numpy().astype(np.float64)
        yrs = sub["year"].to_numpy().astype(np.int32)
        sdir = sub["side_dir"].to_numpy().astype(np.float64)
        rows = []
        for c in new_cols:
            xr = sub[c].to_numpy().astype(np.float64)
            # Check raw AND side_dir-aligned (pick stronger for display)
            best = None
            for tag, x in [("", xr), ("__al", np.where(sdir != 0, xr * sdir, np.nan))]:
                ic, n = spearman_ic(x, y, min_n=100)
                if not np.isfinite(ic):
                    continue
                yics = [spearman_ic(x[yrs == yr], y[yrs == yr], min_n=25)[0] for yr in range(2015, 2020)]
                vy = [v for v in yics if np.isfinite(v)]
                if len(vy) < 2:
                    continue
                sref = 1 if ic >= 0 else -1
                same = sum(1 for v in vy if (v > 0 and sref > 0) or (v < 0 and sref < 0))
                if best is None or abs(ic) > abs(best[2]):
                    best = (f"{c}{tag}", n, ic, same, len(vy), min(vy), max(vy))
            if best:
                rows.append(best)
        rows.sort(key=lambda r: -abs(r[2]))
        print(f"\n=== {grp_name} | y_cont_slot (top 8 new composites) ===")
        for name, n, ic, same, ny, mn, mx in rows[:8]:
            print(f"  {name:30s} n={n:5d} ic={ic:+.4f} same={same}/{ny} [{mn:+.3f}, {mx:+.3f}]")


if __name__ == "__main__":
    main()
