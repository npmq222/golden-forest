"""
One look at 2017-2019 for the deep sequence models, plus LightGBM on the same columns. Rule committed before the look.

    python scripts/confirm_deep_2017_2019.py PANEL OUT lgbm|score YEARS

The networks themselves are trained by research/hunt_2026-12-23/deep/deep.py (one fixed configuration, walk-forward, seeds 0-2 for direction, 0-1 for volatility).

Direction (ridge, MLP, transformer; 60 min, 240 min, 1 day): a network is useful if its ic is above that of ridge by more than 1.645 week-block errors at some
holding time, and its strongest decile earns money after costs there.
Volatility of the next 240 minutes: a network is confirmed if its squared error is at least 3% below the per-symbol HAR with weekly t >= 2 and it is better in each year.
A sequence model is needed only if the GRU is also at least 2% better than LightGBM on the same information, with weekly t >= 2.
LightGBM: 53 columns of deep.py, one setting (31 leaves, rate 0.03, at least 500 rows in a leaf, early stopping on the same validation rows), seeds 0-1.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from goldenforest import feature_lab as L  # noqa: E402

sp = importlib.util.spec_from_file_location("deep", ROOT / "research" / "hunt_2026-12-23" / "deep" / "deep.py")
deep = importlib.util.module_from_spec(sp)
sys.modules["deep"] = deep
sp.loader.exec_module(deep)


def lgbm(D, out: Path, years: list) -> None:
    import lightgbm as lgb
    for y in years:
        tr, va, te = deep.split(D, y)
        mu = np.array([[np.nanmean(D.lv[tr & (D.j == j)])] for j in range(len(deep.OWN))])
        t = D.lv - mu[D.j, 0]
        sd = np.nanstd(np.clip(t[tr], -6, 6), keepdims=True)
        t = np.clip(t / sd, -5, 5)
        ok = np.isfinite(t)
        for s in (0, 1):
            g = lgb.LGBMRegressor(n_estimators=2000, learning_rate=0.03, num_leaves=31, min_child_samples=500, subsample=0.7, subsample_freq=1,
                                  colsample_bytree=0.7, reg_lambda=10, n_jobs=3, random_state=s, verbose=-1)
            g.fit(D.X[tr & ok], t[tr & ok], eval_set=[(D.X[va & ok], t[va & ok])], callbacks=[lgb.early_stopping(50, verbose=False)])
            np.savez_compressed(out / "preds" / f"vol__lgbm__{y}__{s}.npz", k=np.flatnonzero(te), pred=g.predict(D.X[te]).astype(np.float32)[:, None], mu=mu, sd=sd)
            print("lgbm", y, s, "trees", g.best_iteration_, flush=True)


if __name__ == "__main__":
    panel, out, do, years = sys.argv[1], Path(sys.argv[2]), sys.argv[3], [int(y) for y in sys.argv[4].split(",")]
    (out / "preds").mkdir(parents=True, exist_ok=True)
    D = deep.Data(L.load(Path(panel)))
    D.targets()
    if do == "lgbm":
        lgbm(D, out, years)
    else:
        for ref in ("hars", "lgbm"):
            print("reference", ref)
            deep.score_vol(D, out, [ref] + [m for m in ("mlp", "gru", "lgbm", "gru+lgbm") if m != ref], years, [0, 1])
