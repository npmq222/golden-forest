"""
One look at 2017-2019 for the features found blind on 2012-2016 (goldenforest.feature_lab). Rules committed before any hunter had reported.

    python scripts/confirm_features_2017_2019.py HUNT_FOLDER [name ...]

Each hunter hands in at most five finalists in HUNT_FOLDER/<name>/features.py: build(P, daily) -> {feature: (i, s, v, h)}, sign and holding time fixed.
Before the look: the values are causal (check_causal on the full panel) and equal the values of the blind panel where both exist.

    pass     ic > 0 and p < 0.10 on 2017-2019, and ic > 0 in at least two of the three years
    strong   pass, and still significant after Benjamini-Hochberg at 20% over ALL finalists of all hunters

Amendment before the look, after the hunters had reported: a rule with one constant sign at one clock time on (nearly) every weekday is the same in every
week, so the week shift says nothing about it. For such a rule p is the one-sided t-test of its daily outcomes against zero.

Only features that pass enter a model, and they stay there only if the model with them beats the model without them. With N finalists and no real effect,
fewer than 0.10 N would pass by luck: that number is printed next to the count. No second version of a failed feature is tried on these years.
"""

import importlib.util
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from goldenforest import feature_lab as L  # noqa: E402

FIRST, LAST = "2017-01-01", "2019-12-31"
ALPHA, FDR = 0.10, 0.20
DAILY = ROOT / "data" / "derived" / "feature_lab" / "daily"  # daily series and events.csv up to 2019, laid out as in the blind panel


def verdicts(rows: list[dict]) -> list[dict]:
    p = np.array([r.get("p", 1.0) for r in rows])
    o = np.argsort(p)
    ok = p[o] <= FDR * np.arange(1, len(p) + 1) / len(p)
    cut = p[o][np.flatnonzero(ok)[-1]] if ok.any() else -1.0
    for r in rows:
        r["pass"] = bool(r.get("ic", 0) > 0 and r.get("p", 1) < ALPHA and sum(v > 0 for v in r.get("years", {}).values()) >= 2)
        r["strong"] = bool(r["pass"] and r["p"] <= cut)
    return rows


def daily_t_p(P: L.Panel, i, s, v, h) -> float | None:
    """p of the t-test for a constant every-weekday rule, None for any other feature."""
    i, s, v = np.asarray(i), np.asarray(s), np.asarray(v, float)
    k = np.isfinite(v) & (v != 0) & (P.date[i] >= np.datetime64(FIRST)) & (P.date[i] <= np.datetime64(LAST))
    d = P.date[i[k]]
    if not k.any() or np.ptp(v[k]) > 0 or len(np.unique(d)) < 0.8 * np.busday_count(FIRST, LAST):
        return None
    z = np.sign(v[k]) * L.outcomes(P, i[k], s[k], h)["z"]
    u, g = np.unique(d, return_inverse=True)
    ok = np.isfinite(z)
    n = np.bincount(g[ok], minlength=len(u))
    m = (np.bincount(g[ok], z[ok], len(u))[n > 0]) / n[n > 0]
    return round(float(norm.sf(m.mean() / m.std(ddof=1) * np.sqrt(len(m)))), 4)


def hunter(hunt: Path, n: str) -> list[dict]:
    P, B = L.load(ROOT / "data" / "derived" / "feature_lab"), L.load(hunt / "panel_2016")
    sys.path.insert(0, str(hunt / n))
    spec = importlib.util.spec_from_file_location(f"hunt_{n}", hunt / n / "features.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    full, blind = m.build(P, DAILY), m.build(B, hunt / "panel_2016" / "daily")
    assert len(full) <= 5, f"{n}: {len(full)} finalists"
    L.check_causal(P, lambda Q: m.build(Q, DAILY), cuts=(0.55, 0.85))
    rows = []
    for k, (i, s, v, h) in full.items():
        i2, s2, v2, _ = blind[k]
        a = {(int(x), int(y)): z for x, y, z in zip(i, s, v)}
        d = [abs(a.get((int(x), int(y)), np.inf) - z) < 1e-6 + 1e-6 * abs(z) for x, y, z in zip(i2, s2, v2) if np.isfinite(z)]
        r = {"hunter": n, "name": k, "h": h, "same_as_blind": round(float(np.mean(d)), 4)} | L.evaluate(P, i, s, v, h, FIRST, LAST, min_n=20)  # 24 FOMC meetings; first run used 30 and left one finalist unscored
        t = daily_t_p(P, i, s, v, h)
        rows.append(r if t is None else r | {"p": t, "p_kind": "daily t"})
    return rows


def main() -> None:
    hunt = Path(sys.argv[1])
    names = sys.argv[2:] or sorted(d.name for d in hunt.iterdir() if (d / "features.py").exists())
    with ProcessPoolExecutor(2) as ex:
        rows = [r for x in ex.map(hunter, [hunt] * len(names), names) for r in x]
    for r in rows:
        print(json.dumps(r))
    rows = verdicts(rows)
    print(f"\n{sum(r['pass'] for r in rows)} of {len(rows)} pass ({sum(r['strong'] for r in rows)} strong); luck alone gives fewer than {ALPHA * len(rows):.1f}")
    for r in sorted(rows, key=lambda r: r.get("p", 1)):
        print(f"{'STRONG' if r['strong'] else 'pass  ' if r['pass'] else '-     '} {r['hunter']}/{r['name']} h={r['h']} ic {r.get('ic')} p {r.get('p')} years {r.get('years')} gross {r.get('gross')} net {r.get('net')}")
    (hunt / "confirm.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
