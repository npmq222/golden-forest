"""Rules. Each takes (P, b=Blocks, syms) and returns (i, s, v, h). Signs were fixed before scoring."""
import warnings
import numpy as np
from lib import *
warnings.simplefilter("ignore")

def anchor(b, sym):
    """k of the session open, by day: London 08:00 for FX, gold and DAX, 09:30 New York for US indices."""
    return np.full(b.D, ny(9, 30)) if sym in US else b.lon(8)

def cum_nan(x, f):  # running max / min that ignores NaN
    return f.accumulate(np.where(np.isfinite(x), x, -np.inf if f is np.maximum else np.inf), axis=-1)

# 1 session VWAP proxy: follow the side of the variance-weighted average price (Zarattini & Aziz 2023)
def vwap(P, b, syms, h=60, step=12, tw=False):
    o = Out()
    for x in syms:
        a = b(x); A = anchor(b, x); end = ny(15)
        for d in range(b.D):
            k = np.arange(A[d], end + 1); m = a["m"][d, k]; ok = np.isfinite(m)
            w = np.where(ok, 1.0 if tw else np.nan_to_num(a["rv"][d, k]), 0)
            c = np.cumsum(w); avg = np.cumsum(w * np.where(ok, m, 0)) / np.where(c > 0, c, np.nan)
            q = np.arange(step, len(k), step)
            o.adds(d * K + k[q], a["j"], (np.log(m / avg) / a["sig"][d])[q])
    return o.get(b.n, h)

# 2 noise area (Zarattini, Aziz, Barbon 2024): beyond the 14-day mean absolute move from the open at this clock -> follow to the close
def noise(P, b, syms, h="close", first_only=True, step=6):
    o = Out()
    for x in syms:
        a = b(x); A = anchor(b, x); L_ = 72 if x in US else 78
        mv = np.full((b.D, L_), np.nan)
        for d in range(b.D):
            m = a["m"][d, A[d]: A[d] + L_]; op = m[:6][np.isfinite(m[:6])]
            if len(op): mv[d, : len(m)] = np.log(m / op[0])
        c = np.nancumsum(np.abs(mv), 0); n = np.cumsum(np.isfinite(mv), 0)
        for d in range(15, b.D):
            cnt = n[d - 1] - (n[d - 15] if d > 15 else 0); band = (c[d - 1] - c[d - 15]) / np.where(cnt >= 8, cnt, np.nan)
            q = np.arange(step, L_, step); z = mv[d, q]; e = np.abs(z) - band[q]
            hit = q[(e > 0)]
            if first_only: hit = hit[:1]
            for k in hit: o.add(d * K + A[d] + k, a["j"], np.sign(mv[d, k]))
    return o.get(b.n, h)

# 3 opening range breakout; the range must be narrow against its 20-day median (Crabel 1990)
def orb(P, b, syms, bars=6, narrow=True, h="close", ses="own"):
    o = Out()
    for x in syms:
        a = b(x)
        A = anchor(b, x) if ses == "own" else np.full(b.D, ny(9, 30) if x in IX else ny(8))
        W = np.array([np.nanmax(a["hi"][d, A[d] + 1: A[d] + 1 + bars]) - np.nanmin(a["lo"][d, A[d] + 1: A[d] + 1 + bars]) for d in range(b.D)]) / a["C"]
        for d in range(20, b.D):
            r = a["hi"][d, A[d] + 1: A[d] + 1 + bars]
            if np.isfinite(r).sum() < bars - 1: continue
            u, l = np.nanmax(r), np.nanmin(a["lo"][d, A[d] + 1: A[d] + 1 + bars])
            w = np.array([np.nan]); 
            # width relative to the close before, trailing median
            pw = Wt(W, a, d)
            if not np.isfinite(pw[1]) or (narrow and pw[0] > pw[1]): continue
            k = np.arange(A[d] + 1 + bars, A[d] + 1 + bars + 48); m = a["m"][d, k]
            hit = np.flatnonzero((m > u) | (m < l))
            if len(hit): o.add(d * K + k[hit[0]], a["j"], 1 if m[hit[0]] > u else -1)
    return o.get(b.n, h)

def Wt(W, a, d):
    # W used the day's own close as divisor: replace it with the range in units known at the time
    raw = W[d] * a["C"][d]; p = W[d - 20: d] * a["C"][d - 20: d]
    return raw, (np.nanmedian(p) if np.isfinite(p).sum() >= 10 else np.nan)

def levels(b, a, n=1):
    p = b.prev(a, n); bad = (p < 0).any(1)
    hh = np.nanmax(a["H"][np.maximum(p, 0)], 1); ll = np.nanmin(a["L"][np.maximum(p, 0)], 1)
    hh[bad] = np.nan; ll[bad] = np.nan
    return hh, ll

# 4 failed breakout of the previous day's (n=1) or 5-day (n=5) extreme: outside, then back inside within `within` bars -> fade (Connors & Raschke 1995)
def failed(P, b, syms, n=1, within=12, depth=0.03, h=240):
    o = Out()
    for x in syms:
        a = b(x); hh, ll = levels(b, a, n)
        for d in range(b.D):
            if not np.isfinite(hh[d] + ll[d] + a["sig"][d]): continue
            m = a["m"][d]
            for lev, sg in ((hh[d], 1), (ll[d], -1)):
                ext = sg * np.log((a["hi"] if sg > 0 else a["lo"])[d] / lev) / a["sig"][d]
                out = np.flatnonzero(ext > 0)
                if not len(out) or sg * (np.nan_to_num(m[max(out[0] - 1, 0)], nan=lev) - lev) > 0: continue
                k = np.arange(out[0], min(out[0] + within + 1, 276))
                inside = np.flatnonzero((sg * (lev - m[k]) > 0) & (np.fmax.accumulate(ext[k]) > depth))
                if len(inside): o.add(d * K + k[inside[0]], a["j"], -sg)
    return o.get(b.n, h)

# 5 accepted breakout: the bar closes beyond the level for `hold` bars in a row -> follow
def accepted(P, b, syms, n=1, hold=24, h="1d"):
    o = Out()
    for x in syms:
        a = b(x); hh, ll = levels(b, a, n)
        for d in range(b.D):
            if not np.isfinite(hh[d] + ll[d]): continue
            m = a["m"][d]
            for lev, sg in ((hh[d], 1), (ll[d], -1)):
                y = np.where(sg * (m - lev) > 0, 1, 0); c = np.cumsum(y); run = c[hold:] - c[:-hold]
                k = np.flatnonzero(run == hold)
                k = k[k + hold < 276]
                if len(k): o.add(d * K + k[0] + hold, a["j"], sg)
    return o.get(b.n, h)

# 6 NR7 or inside day, then the first break of that day's range -> follow (Crabel 1990)
def nr7(P, b, syms, h="1d", mode="nr7"):
    o = Out()
    for x in syms:
        a = b(x); p = b.prev(a, 7)
        R = np.log(a["H"] / a["L"])
        for d in range(b.D):
            if (p[d] < 0).any(): continue
            q = p[d]; r = R[q]
            ok = r[-1] <= r.min() if mode == "nr7" else a["H"][q[-1]] < a["H"][q[-2]] and a["L"][q[-1]] > a["L"][q[-2]]
            if not ok: continue
            m = a["m"][d, :276]; u, l = a["H"][q[-1]], a["L"][q[-1]]
            hit = np.flatnonzero((m > u) | (m < l))
            if len(hit): o.add(d * K + hit[0], a["j"], 1 if m[hit[0]] > u else -1)
    return o.get(b.n, h)

# 7 value area 80% rule (Steidlmayer; Dalton 1990): opens outside yesterday's 70% time-at-price area, then two half-hour closes inside -> to the other edge
def va(P, b, syms, h="close"):
    o = Out()
    for x in syms:
        a = b(x); p = b.prev(a, 1)[:, 0]; A = anchor(b, x)
        for d in range(b.D):
            if p[d] < 0 or not np.isfinite(a["sig"][d]): continue
            y = a["m"][p[d]]; y = y[np.isfinite(y)]; bs = a["sig"][d] * y[-1] / 20
            z = np.round(y / bs).astype(int); lo = z.min(); c = np.bincount(z - lo); i0 = i1 = int(c.argmax()); s = c[i0]
            while s < 0.7 * c.sum():
                up = c[i1 + 1] if i1 + 1 < len(c) else -1; dn = c[i0 - 1] if i0 > 0 else -1
                if up >= dn: i1 += 1; s += up
                else: i0 -= 1; s += dn
            val, vah = (i0 + lo - .5) * bs, (i1 + lo + .5) * bs
            m = a["m"][d]; op = m[A[d]: A[d] + 6]; op = op[np.isfinite(op)]
            if not len(op): continue
            sg = 1 if op[0] < val else -1 if op[0] > vah else 0
            if not sg: continue
            q = np.arange(A[d] + 6, min(A[d] + 61, ny(14)), 6); ins = (m[q] > val) & (m[q] < vah)
            t = np.flatnonzero(ins[1:] & ins[:-1])
            if len(t): o.add(d * K + q[t[0] + 1], a["j"], sg)
    return o.get(b.n, h)

# 8 floor pivots: first touch of R1/S1 (or R2/S2) -> fade (Osler 2000: published levels interrupt trends)
def pivot(P, b, syms, lev=2, h=120):
    o = Out()
    for x in syms:
        a = b(x); p = b.prev(a, 1)[:, 0]
        for d in range(b.D):
            if p[d] < 0: continue
            H, Lo, C = a["H"][p[d]], a["L"][p[d]], a["C"][p[d]]; pv = (H + Lo + C) / 3
            R, S = (2 * pv - Lo, 2 * pv - H) if lev == 1 else (pv + H - Lo, pv - H + Lo)
            for up in (True, False):
                hit = np.flatnonzero(a["hi"][d, :264] >= R if up else a["lo"][d, :264] <= S)
                if len(hit): o.add(d * K + hit[0], a["j"], -1 if up else 1)
    return o.get(b.n, h)

def flat(b, a):  # log mid, last value carried at most 12 bars
    m = np.log(a["m"].ravel()); idx = np.where(np.isfinite(m), np.arange(len(m)), -1); idx = np.maximum.accumulate(idx)
    return np.where((idx >= 0) & (np.arange(len(m)) - idx <= 12), m[np.maximum(idx, 0)], np.nan)

CLK = [ny(3), ny(6), ny(9), ny(12), ny(15)]
def lag(b, a, d, k, days):
    """log mid at the same clock `days` weekdays earlier, or the last close before it when closed"""
    return a["f"][d * K + k - days * K]

# 9 five-day trend with a pullback of the last 4 hours: both timeframes disagree -> with the trend, sized by the pullback
def pullback(P, b, syms, h="1d", days=5, tmin=1.0):
    o = Out()
    for x in syms:
        a = b(x); f = flat(b, a)
        for k in CLK:
            i = np.arange(days + 1, b.D) * K + k; sg = np.repeat(a["sig"], K)[i]
            T = (f[i - 48] - f[i - 48 - days * K]) / sg / np.sqrt(days); r = (f[i] - f[i - 48]) / sg
            v = np.where((np.abs(T) > tmin) & (np.sign(T) != np.sign(r)), np.sign(T) * np.abs(r), 0)
            o.adds(i, a["j"], v)
    return o.get(b.n, h)

# 10 regime switch: variance ratio of the last 10 days (30-minute against 4-hour returns) decides follow or fade of the last 4 hours
def regime(P, b, syms, h=240, mode="vr"):
    o = Out()
    for x in syms:
        a = b(x); f = flat(b, a); g = f[5::6]; r1 = np.diff(g, prepend=np.nan); r8 = np.full(len(g), np.nan); r8[8:] = g[8:] - g[:-8]
        W = 480; e1, e8 = r1**2, r8**2
        c1, c8, n1, n8 = np.nancumsum(e1), np.nancumsum(e8), np.cumsum(np.isfinite(e1)), np.cumsum(np.isfinite(e8))
        ab = np.nancumsum(np.abs(r1))
        for k in CLK:
            q = np.arange(11, b.D) * 48 + (k - 5) // 6; i = q * 6 + 5
            v1 = (c1[q] - c1[q - W]) / np.maximum(n1[q] - n1[q - W], 1); v8 = (c8[q] - c8[q - W]) / np.maximum(n8[q] - n8[q - W], 1)
            r = (g[q] - g[q - 8]) / np.repeat(a["sig"], K)[i]
            if mode == "vr": w = v8 / (8 * v1) - 1
            else: w = np.abs(g[q] - g[q - 48]) / (ab[q] - ab[q - 48]) - 0.115  # Kaufman efficiency of 24 h; 0.115 was set before scoring by a slip: a random walk of 48 steps gives 1/sqrt(48) = 0.144. Not retuned.
            w = np.where(n8[q] - n8[q - W] >= 100, w, np.nan)
            o.adds(i, a["j"], w * r)
    return o.get(b.n, h)

# 11 wick imbalance of the finished day at a 5-day extreme: long lower wick at a new low -> up
def wick(P, b, syms, h="1d", n=5):
    o = Out()
    for x in syms:
        a = b(x); p = b.prev(a, n + 1); k = ny(3)
        for d in range(b.D):
            q = p[d]
            if (q < 0).any(): continue
            t = q[-1]; H, Lo, C = a["H"][t], a["L"][t], a["C"][t]; O = a["m"][t]; O = O[np.isfinite(O)][0]; sg = a["sig"][t]
            up, dn = np.log(H / max(O, C)) / sg, np.log(min(O, C) / Lo) / sg
            v = (dn if Lo < a["L"][q[:-1]].min() else 0) - (up if H > a["H"][q[:-1]].max() else 0)
            o.add(d * K + (k if x not in US else ny(9, 50)), a["j"], v)
    return o.get(b.n, h)

# 12 round numbers (Osler 2003, 2005): first close beyond a 00 level not crossed in the last 24 hours -> follow
STEP = {"USDJPY": 1.0, "XAUUSD": 10.0, "USA500IDXUSD": 25.0, "USATECHIDXUSD": 50.0, "USA30IDXUSD": 100.0, "DEUIDXEUR": 100.0}
def rnd(P, b, syms, h=60, shift=0.0, fade_before=False):
    o = Out()
    for x in syms:
        a = b(x); st = STEP.get(x, 0.01); y = np.exp(flat(b, a)) / st - shift; c = np.floor(y)
        t = np.flatnonzero(np.isfinite(y[1:]) & np.isfinite(y[:-1]) & (c[1:] != c[:-1])) + 1
        for i in t:
            if i < K or not np.isfinite(a["m"].ravel()[i]): continue
            up = y[i] > y[i - 1]; lev = c[i] if up else c[i] + 1
            w = y[i - K: i]; 
            if (np.nanmax(w) < lev) if up else (np.nanmin(w) > lev): o.add(i, a["j"], 1 if up else -1)
    return o.get(b.n, h)

# 13 directional change (Glattfelder, Dupuis & Olsen 2011): reversal of theta*sig from the last extreme -> the overshoot goes on
def dc(P, b, syms, theta=0.5, h=240, struct=False):
    o = Out()
    for x in syms:
        a = b(x); f = flat(b, a); sg = np.repeat(a["sig"], K); mode, ex = 1, np.nan; piv = []
        for i in np.flatnonzero(np.isfinite(f) & np.isfinite(sg)):
            if not np.isfinite(ex): ex = f[i]
            if mode * (f[i] - ex) > 0: ex = f[i]
            elif mode * (ex - f[i]) >= theta * sg[i]:
                piv.append(ex); mode = -mode; ex = f[i]
                if np.isfinite(a["m"].ravel()[i]):
                    ok = True
                    if struct:  # higher low after higher high (or mirror): swing structure agrees with the turn
                        ok = len(piv) >= 4 and mode * (piv[-1] - piv[-3]) > 0 and mode * (piv[-2] - piv[-4]) > 0
                    if ok: o.add(i, a["j"], mode)
    return o.get(b.n, h)

# 14 three pushes: three successive swing extremes in one direction with shrinking increments, third turn confirmed -> reversal
def push3(P, b, syms, theta=0.35, h=240):
    o = Out()
    for x in syms:
        a = b(x); f = flat(b, a); sg = np.repeat(a["sig"], K); mode, ex = 1, np.nan; piv = []
        for i in np.flatnonzero(np.isfinite(f) & np.isfinite(sg)):
            if not np.isfinite(ex): ex = f[i]
            if mode * (f[i] - ex) > 0: ex = f[i]
            elif mode * (ex - f[i]) >= theta * sg[i]:
                piv.append(ex); old = mode; mode = -mode; ex = f[i]
                if len(piv) >= 5 and np.isfinite(a["m"].ravel()[i]):
                    d1, d2 = old * (piv[-3] - piv[-5]), old * (piv[-1] - piv[-3])
                    if d1 > 0 and 0 < d2 < d1: o.add(i, a["j"], -old)
    return o.get(b.n, h)

# 15 weekly opening range: Monday's range broken on Tuesday-Thursday -> follow
def monday(P, b, syms, h="1d"):
    o = Out()
    for x in syms:
        a = b(x)
        for w in range(b.D // 5 + 1):
            d0 = w * 5
            if d0 >= b.D or not a["ok"][d0]: continue
            u, l = a["H"][d0], a["L"][d0]; m = a["m"][d0 + 1: d0 + 4].ravel(); hit = np.flatnonzero((m > u) | (m < l))
            if len(hit) and hit[0] % K < 276: o.add((d0 + 1) * K + hit[0], a["j"], 1 if m[hit[0]] > u else -1)
    return o.get(b.n, h)

# 16 IBS: close within the day's range, decided 15:45 New York, faded for a day (Pagonidis 2013), indices
def ibs(P, b, syms, h="1d"):
    o = Out(); k = ny(15, 45)
    for x in syms:
        a = b(x)
        for d in range(b.D):
            s0 = ny(9, 30) if x in US else b.lon(8)[d]
            hi, lo, m = a["hi"][d, s0: k + 1], a["lo"][d, s0: k + 1], a["m"][d, k]
            if np.isfinite(hi).sum() > 40: o.add(d * K + k, a["j"], 0.5 - (m - np.nanmin(lo)) / (np.nanmax(hi) - np.nanmin(lo)))
    return o.get(b.n, h)

# 17 cubic trend law (Safari & Schmidhuber 2025; Schmidhuber 2021): trends of a few hours to days go on when weak and revert when strong
def cubic(P, b, syms, h="1d", days=1, c=1.5):
    o = Out()
    for x in syms:
        a = b(x); f = flat(b, a)
        for k in CLK:
            i = np.arange(days, b.D) * K + k; u = (f[i] - f[i - days * K]) / np.repeat(a["sig"], K)[i] / np.sqrt(days)
            u = np.clip(u, -2.5, 2.5); o.adds(i, a["j"], u * (1 - (u / c)**2))
    return o.get(b.n, h)

# 18 stalled London move: a London morning trend whose last two hours made no new extreme by 09:00 New York -> fade (time stops)
def stall(P, b, syms, h=240):
    o = Out(); k = ny(9)
    for x in syms:
        a = b(x); A = b.lon(8)
        for d in range(b.D):
            s = slice(A[d], k + 1); op, m = a["m"][d, A[d]], a["m"][d, k]
            hi, lo = a["hi"][d, s], a["lo"][d, s]; z = np.log(m / op) / a["sig"][d]
            if not np.isfinite(z) or abs(z) < 0.3: continue
            ext = np.nanargmax(hi) if z > 0 else np.nanargmin(lo)
            if len(hi) - 1 - ext >= 24: o.add(d * K + k, a["j"], -z)
    return o.get(b.n, h)
