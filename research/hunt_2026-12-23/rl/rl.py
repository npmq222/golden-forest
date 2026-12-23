"""
Is reinforcement learning suitable for FX, gold and index CFDs within the day and the week?

    python rl.py PANEL [--daily DIR] --job day|week|bandit|exits [--data real|placebo|fast|slow] [--seeds 5] [--only m1,m2]
    python rl.py PANEL --job table

Units: a position in [-1, 1] is a multiple of one daily volatility (sig, known at the start of the episode), so rewards are in "daily sigmas".
Fills: mid one minute after the decision; half the quoted spread plus commission on every change of position (0.6 bp a night in the weekly setting).
day    a decision every 30 minutes, 18:00 to 15:30 New York (indices 03:00 to 15:30), flat at 16:00      week   every 4 hours, Sunday 20:00 to Friday 16:00
data   real; placebo = whole weeks of returns permuted; fast / slow = placebo returns, random sign for each week, plus a planted signal (one more input column):
       fast: AR(1), half-life 4 hours, ic on the 30-minute return      slow: one value for each day, ic on the return of the day
All configurations were fixed before any test year was scored. Everything scored is appended to ledger.jsonl next to this file.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn

sys.path.insert(0, "D:/Projects/golden-forest/golden-forest-extracted/src")
from goldenforest import feature_lab as L  # noqa: E402

torch.set_num_threads(2)
HERE = Path(__file__).resolve().parent
SYMS = ["EURUSD", "USDJPY", "XAUUSD", "USA500IDXUSD", "USA30IDXUSD", "DEUIDXEUR"]
FLOOR_BP = {"USA500IDXUSD": 1.5, "USA30IDXUSD": 1.0, "DEUIDXEUR": 0.8}  # quotes with bid = ask (2012-2013) are not free
LAM = 0.1  # risk aversion on the PnL of one symbol and episode
HID = 32
A3 = torch.tensor([-1.0, 0.0, 1.0])


# ---------------------------------------------------------------- data
def ffill(x):
    i = np.where(np.isfinite(x), np.arange(len(x)), -1)
    i = np.maximum.accumulate(i)
    return np.where(i >= 0, x[np.maximum(i, 0)], np.nan)


def asof(t, ms, v):
    j = np.searchsorted(ms, t, "right") - 1
    return np.where(j >= 0, v[np.maximum(j, 0)], np.nan)


def features(P, rows, daily):
    """rows: any array of row numbers -> (*rows.shape, S, F). Everything is known at the end of the row's bar."""
    n = len(P.t)
    v = pl.read_parquet(Path(daily) / "vix.parquet").sort("available_ms").with_columns(l=pl.col("close").log())
    v = v.with_columns(m=pl.col("l").rolling_mean(250, min_samples=100), d=pl.col("l") - pl.col("l").shift(5))
    vz = asof(P.t[rows], v["available_ms"].to_numpy(), ((v["l"] - v["m"]) / 0.25).to_numpy())
    vd = asof(P.t[rows], v["available_ms"].to_numpy(), (v["d"] / 0.15).to_numpy())
    out, lead = [], {}
    lm = {s: ffill(np.log(P.mid(s))) for s in dict.fromkeys(SYMS + ["USA500IDXUSD", "EURUSD"])}
    for s in ("USA500IDXUSD", "EURUSD"):
        sg = np.maximum(P.sig[:, P.s(s)].astype(float)[rows], 1e-4)
        lead[s] = (lm[s][rows] - lm[s][np.maximum(rows - 12, 0)]) / (sg * np.sqrt(12 / 288))
    tod = (P.slot[rows] % 288 + 1) / 288
    for s in SYMS:
        j = P.s(s)
        m, sg = lm[s], np.maximum(P.sig[:, j].astype(float)[rows], 1e-4)
        c = [(m[rows] - m[np.maximum(rows - k, 0)]) / (sg * np.sqrt(k / 288)) for k in (6, 12, 24, 48, 96, 288, 1440, 5760)]
        c.append((m[rows] - m[np.maximum(rows - (P.slot[rows] % 288) - 1, 0)]) / sg)
        hi, lo = (pl.Series(np.asarray(P.f[k][:, j], float)).fill_nan(None).log() for k in ("hi", "lo"))
        for k in (288, 1440):
            a, b = hi.rolling_max(k, min_samples=1).to_numpy()[rows], lo.rolling_min(k, min_samples=1).to_numpy()[rows]
            c.append(2 * (m[rows] - b) / np.maximum(a - b, 1e-6) - 1)
        q = np.concatenate([[0], np.cumsum(np.nan_to_num(np.asarray(P.rv[:, j], float)))])
        c += [np.log(np.sqrt(np.maximum(q[rows + 1] - q[np.maximum(rows + 1 - k, 0)], 1e-10)) / (sg * np.sqrt(k / 288))) for k in (24, 288)]
        c += [vz, vd, lead["USA500IDXUSD"], lead["EURUSD"]]
        c += [np.sin(2 * np.pi * tod), np.cos(2 * np.pi * tod), (P.slot[rows] // 288) / 2.0 - 1]
        c += [np.full(rows.shape, float(s == z)) for z in SYMS]
        out.append(np.stack(c, -1))
    assert rows.max() < n
    return np.nan_to_num(np.clip(np.stack(out, -2), -8, 8), nan=0.0).astype(np.float32)


NF_CONT = 20  # the first 20 columns are standardised, the rest are dummies


class Data:
    """X [W, D, S, T, F]   r [W, D, S, T] return of each step in sig   c [W, D, S, T+1] cost of one unit of turnover in sig   ok [W, D, S, T]   night [W, D, S, T]"""

    def __init__(self, P, daily, kind):
        r_ = L._rows(P)
        self.kind, W = kind, len(r_)
        if kind == "day":
            sl = 11 + 6 * np.arange(45)[None, :] + 288 * np.arange(5)[:, None]
        else:
            sl = (35 + 48 * np.arange(30))[None, :]
        rows = r_[:, sl.ravel()].reshape(W, *sl.shape)
        keep = (rows >= 0).all((1, 2))
        rows = rows[keep]
        self.first = P.date[rows[:, 0, 0]] + np.timedelta64(1, "D")  # Monday of the week
        self.rows = rows
        W, D, T1 = rows.shape
        self.W, self.D, self.S, self.T = W, D, len(SYMS), T1 - 1
        self.X = features(P, rows[..., :-1], daily).transpose(0, 1, 3, 2, 4)
        r, c, ok = [], [], []
        for s in SYMS:
            j = P.s(s)
            b, a = (np.asarray(P.f[k][:, j], float) for k in ("bid1", "ask1"))
            m = 0.5 * (a + b)
            sp = np.maximum(1e4 * (a - b) / m, FLOOR_BP.get(s, 0.0))
            good = np.isfinite(m[rows])
            if L.kind(s) == "index" and kind == "day":
                good &= (P.minute[rows] >= 180) & (P.minute[rows] <= 960)
            mf, sf = ffill(m)[rows], ffill(sp)[rows]
            sg = np.maximum(np.asarray(P.sig[:, j], float)[rows[:, :, :1]], 1e-4)
            x = (mf[..., 1:] / mf[..., :-1] - 1) / sg
            r.append(np.nan_to_num(x)), c.append(np.nan_to_num((sf / 2 + L.COMMISSION_BP[L.kind(s)]) / 1e4 / sg, nan=1.0))
            ok.append(good[..., :-1])
        self.r, self.c, self.ok = (np.stack(z, 2).astype(np.float32) for z in (r, c, ok))
        sg0 = np.stack([np.maximum(np.asarray(P.sig[:, P.s(s)], float)[rows[:, :, 0]], 1e-4) for s in SYMS], 2)[..., None]
        nt = (P.slot[rows[..., :-1]] // 288 != P.slot[rows[..., 1:]] // 288).astype(np.float32)[:, :, None, :]
        self.night = np.nan_to_num(nt * L.NIGHT_BP / 1e4 / sg0).astype(np.float32)
        # a position can only exist after a first valid quote; returns before it do not matter
        self.year = self.first.astype("datetime64[Y]").astype(int) + 1970

    def split(self, year, last=None):
        w = np.arange(self.W)
        te = w[(self.year >= year) & (self.year <= (last or year))]
        tr = w[(self.year < year) & (self.first >= np.datetime64("2011-11-01"))][:-1]  # one week of embargo
        return tr, te


def shuffled(r, idx, rng, sign):
    """whole weeks of returns permuted inside idx, cross-section and clock kept"""
    q = rng.permutation(idx)
    x = r[q].copy()
    return x * rng.choice([-1, 1], len(q)).reshape(-1, *[1] * (r.ndim - 1)).astype(np.float32) if sign else x


class Fold:
    """Flat torch tensors [N, T, F] of one train and one test part; N = weeks * days * symbols."""

    def __init__(self, d: Data, tr, te, data="real", ic=0.0, seed=0, mult=1):
        tr = np.tile(tr, mult)  # planted data only: more weeks with new signals and newly dealt returns
        rng = np.random.default_rng(1000 + seed)
        self.d, self.ic, self.data = d, ic, data
        X = {"tr": d.X[tr], "te": d.X[te]}
        r = {"tr": d.r[tr], "te": d.r[te]}
        self.mu = {}
        if data != "real":
            r = {k: shuffled(d.r, i, rng, data != "placebo") for k, i in (("tr", tr), ("te", te))}
        if data in ("fast", "slow"):
            ok = d.ok[tr] > 0
            for k in r:
                sh = r[k].shape
                if data == "fast":
                    phi = 0.5 ** (1 / 8)
                    sd = np.array([r["tr"][:, :, s][ok[:, :, s]].std() for s in range(d.S)])
                    e = rng.standard_normal(sh)
                    s = np.empty(sh)
                    s[..., 0] = e[..., 0]
                    for t in range(1, d.T):
                        s[..., t] = phi * s[..., t - 1] + np.sqrt(1 - phi**2) * e[..., t]
                    amp = ic * sd
                else:
                    n = np.array([ok[:, :, s].sum(-1).max() for s in range(d.S)])
                    sd = np.array([(r["tr"][:, :, s] * ok[:, :, s]).sum(-1).std() for s in range(d.S)])
                    s = np.broadcast_to(rng.standard_normal(sh[:-1] + (1,)), sh)
                    amp = ic * sd / n
                self.amp = amp
                self.mu[k] = (amp[None, None, :, None] * s).astype(np.float32)
                X[k] = np.concatenate([s[..., None].astype(np.float32), X[k]], -1)
                r[k] = r[k] + self.mu[k]
        nc = NF_CONT + (data in ("fast", "slow"))
        m, sd = X["tr"].reshape(-1, X["tr"].shape[-1]).mean(0), X["tr"].reshape(-1, X["tr"].shape[-1]).std(0) + 1e-6
        m[nc:], sd[nc:] = 0, 1
        left = np.linspace(1, 1 / d.T, d.T, dtype=np.float32)
        self.t = {}
        for k, i in (("tr", tr), ("te", te)):
            x = X.pop(k).astype(np.float32, copy=False)
            x -= m.astype(np.float32)
            x /= sd.astype(np.float32)
            np.clip(x, -4, 4, out=x)
            c = d.c[i]
            x = np.concatenate([x, (20 * c[..., :-1])[..., None].clip(0, 4), np.broadcast_to(left, x.shape[:-1])[..., None]], -1).astype(np.float32)
            f = lambda z: torch.from_numpy(np.array(z)).flatten(0, 2)  # noqa: E731
            self.t[k] = dict(X=f(x), r=f(r[k]), c=f(c), ok=f(d.ok[i]), n=f(np.broadcast_to(d.night[i], r[k].shape)))
        self.F = self.t["tr"]["X"].shape[-1]

    def batches(self, days, rng):
        """whole days (weeks) with their six symbols"""
        S = self.d.S
        e = rng.permutation(len(self.t["tr"]["r"]) // S)
        for a in range(0, len(e) - days // 2, days):
            i = (e[a:a + days, None] * S + np.arange(S)).ravel()
            yield {k: v[i] for k, v in self.t["tr"].items()}


# ---------------------------------------------------------------- accounting
def pnl(b, pos):
    """pos [N, T] held during each step -> gross and net PnL of each episode, turnover"""
    prev = torch.cat([torch.zeros_like(pos[:, :1]), pos], 1)
    nxt = torch.cat([pos, torch.zeros_like(pos[:, :1])], 1)
    dx = (nxt - prev).abs()
    g = (pos * b["r"]).sum(1)
    return g, g - (dx * b["c"]).sum(1) - (pos.abs() * b["n"]).sum(1), dx.sum(1)


def summary(fold, pos):
    d, b = fold.d, fold.t["te"]
    g, n, dx = (x.reshape(-1, d.S).double().numpy() for x in pnl(b, pos))
    per_year = 252 if d.kind == "day" else 52
    days = 1 if d.kind == "day" else 5
    sh = lambda x: float(x.mean() / x.std() * np.sqrt(per_year)) if x.std() > 1e-9 else 0.0  # noqa: E731
    o = dict(net=sh(n.mean(1)), gross=sh(g.mean(1)), turn=float(dx.mean() / days), expo=float(pos.abs().mean()), net_us=sh(n[:, 3:5].mean(1)),
             net_fx=sh(n[:, :2].mean(1)), net_xau=sh(n[:, 2]), net_dax=sh(n[:, 5]), mean_net=float(n.mean() / days))
    if "te" in fold.mu:  # expectation with the noise removed
        mu = torch.from_numpy(fold.mu["te"]).flatten(0, 2)
        o["e_net"] = float(pnl({**b, "r": mu}, pos)[1].mean())
    return o, n.mean(1), g.mean(1)


# ---------------------------------------------------------------- setting A: direct policy optimisation
class Policy(nn.Module):
    def __init__(self, F, hid=HID, out=1):
        super().__init__()
        self.hid = hid
        self.x = nn.Linear(F, hid or out)
        self.p = nn.Linear(1, hid or out, bias=False)
        self.o = nn.Linear(hid, out) if hid else nn.Identity()
        nn.init.zeros_(self.p.weight)
        if hid:
            nn.init.normal_(self.o.weight, std=0.05), nn.init.zeros_(self.o.bias)
        else:
            nn.init.zeros_(self.x.bias), nn.init.normal_(self.x.weight, std=0.02)

    def head(self, h, prev):
        h = h + self.p(prev[:, None])
        return self.o(torch.tanh(h)) if self.hid else h


def roll(net, b, act):
    h, prev, out = net.x(b["X"]), torch.zeros(len(b["r"])), []
    for t in range(h.shape[1]):
        a = act(net.head(h[:, t], prev))
        prev = torch.where(b["ok"][:, t] > 0, a, prev)
        out.append(prev)
    return torch.stack(out, 1)


def direct(fold, seed, hid=HID, epochs=20, lr=2e-3, wd=1e-3):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Policy(fold.F, hid)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=wd)
    act = lambda o: torch.tanh(o[:, 0])  # noqa: E731
    days = 32 if fold.d.kind == "day" else 16
    for _ in range(epochs):
        for b in fold.batches(days, rng):
            n = pnl(b, roll(net, b, act))[1]
            loss = -(n.mean() - 0.5 * LAM * n.var())
            opt.zero_grad(), loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
    with torch.no_grad():
        return roll(net, fold.t["te"], act)


# ---------------------------------------------------------------- setting B: value-based and actor-critic, actions -1, 0, 1
SCALE = 7.0  # rewards of about one unit for each step
GAMMA = 0.99


def greedy(o):
    return A3[o[:, :3].argmax(1)]


def ppo(fold, seed, epochs=8, lr=1e-3):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pi, vf = Policy(fold.F, HID, 3), Policy(fold.F, HID, 1)
    opt = torch.optim.Adam([*pi.parameters(), *vf.parameters()], lr)
    days = 64 if fold.d.kind == "day" else 32
    for _ in range(epochs):
        for b in fold.batches(days, rng):
            N, T = b["r"].shape
            with torch.no_grad():
                hp, hv = pi.x(b["X"]), vf.x(b["X"])
                prev = torch.zeros(N)
                S = {k: [] for k in "pavlr"}
                for t in range(T):
                    lp = torch.log_softmax(pi.head(hp[:, t], prev), 1)
                    a = torch.multinomial(lp.exp(), 1)[:, 0]
                    new = torch.where(b["ok"][:, t] > 0, A3[a], prev)
                    g = new * b["r"][:, t]
                    rw = g - 0.5 * LAM * g**2 - (new - prev).abs() * b["c"][:, t] - new.abs() * b["n"][:, t]
                    if t == T - 1:
                        rw = rw - new.abs() * b["c"][:, T]
                    for k, z in zip("pavlr", (prev, a, vf.head(hv[:, t], prev)[:, 0], lp.gather(1, a[:, None])[:, 0], rw * SCALE)):
                        S[k].append(z)
                    prev = new
                S = {k: torch.stack(v, 1) for k, v in S.items()}
                adv, g = torch.zeros(N, T), torch.zeros(N)
                for t in reversed(range(T)):
                    nv = S["v"][:, t + 1] if t < T - 1 else 0.0
                    g = S["r"][:, t] + GAMMA * nv - S["v"][:, t] + GAMMA * 0.95 * g
                    adv[:, t] = g
                ret = adv + S["v"]
            k = torch.nonzero(b["ok"].reshape(-1) > 0)[:, 0]
            X, fl = b["X"].reshape(-1, fold.F), {q: v.reshape(-1) for q, v in {**S, "adv": adv, "ret": ret}.items()}
            for _ in range(4):
                for i in k[torch.randperm(len(k))].split(4096):
                    if len(i) < 64:  # a leftover of one sample has no standard deviation
                        continue
                    lp = torch.log_softmax(pi.head(pi.x(X[i]), fl["p"][i]), 1)
                    q = (lp.gather(1, fl["a"][i, None])[:, 0] - fl["l"][i]).exp()
                    ad = (fl["adv"][i] - fl["adv"][i].mean()) / (fl["adv"][i].std() + 1e-6)
                    loss = -torch.minimum(q * ad, q.clamp(0.8, 1.2) * ad).mean() + 0.01 * (lp.exp() * lp).sum(1).mean()
                    loss = loss + 0.5 * ((vf.head(vf.x(X[i]), fl["p"][i])[:, 0] - fl["ret"][i]) ** 2).mean()
                    opt.zero_grad(), loss.backward()
                    nn.utils.clip_grad_norm_([*pi.parameters(), *vf.parameters()], 0.5)
                    opt.step()
    with torch.no_grad():
        return roll(pi, fold.t["te"], greedy)


def dqn(fold, seed, epochs=8, lr=1e-3):
    """double DQN with replay of the transitions that its own epsilon-greedy policy has seen"""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    q, tg = Policy(fold.F, HID, 3), Policy(fold.F, HID, 3)
    tg.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr)
    days = 64 if fold.d.kind == "day" else 32
    mem, step, it, total = [], 0, 0, epochs * (len(fold.t["tr"]["r"]) // 6 // days + 1)
    for _ in range(epochs):
        for b in fold.batches(days, rng):
            eps = max(0.05, 1.0 - 1.5 * it / total)
            it += 1
            N, T = b["r"].shape
            with torch.no_grad():
                h, prev = q.x(b["X"]), torch.zeros(N)
                ps, ac, rs = [], [], []
                for t in range(T):
                    a = torch.where(torch.rand(N) < eps, torch.randint(0, 3, (N,)), q.head(h[:, t], prev).argmax(1))
                    a = torch.where(b["ok"][:, t] > 0, a, (prev + 1).long())
                    new = A3[a]
                    g = new * b["r"][:, t]
                    rw = g - 0.5 * LAM * g**2 - (new - prev).abs() * b["c"][:, t] - new.abs() * b["n"][:, t]
                    if t == T - 1:
                        rw = rw - new.abs() * b["c"][:, T]
                    ps.append(prev), ac.append(a), rs.append(rw * SCALE)
                    prev = new
            mem = (mem + [(b["X"], torch.stack(ps, 1), torch.stack(ac, 1), torch.stack(rs, 1), b["ok"])])[-8:]
            for _ in range(24):
                X, p_, a_, r_, ok = mem[rng.integers(len(mem))]
                n, t = torch.randint(0, len(p_), (1024,)), torch.randint(0, T, (1024,))
                last = t == T - 1
                t2 = (t + 1).clamp(max=T - 1)
                with torch.no_grad():
                    new = A3[a_[n, t]]
                    best = q.head(q.x(X[n, t2]), new).argmax(1)
                    best = torch.where(ok[n, t2] > 0, best, (new + 1).long())
                    y = r_[n, t] + GAMMA * (~last) * tg.head(tg.x(X[n, t2]), new).gather(1, best[:, None])[:, 0]
                loss = nn.functional.smooth_l1_loss(q.head(q.x(X[n, t]), p_[n, t]).gather(1, a_[n, t][:, None])[:, 0], y)
                opt.zero_grad(), loss.backward()
                opt.step()
                step += 1
                if step % 100 == 0:
                    tg.load_state_dict(q.state_dict())
    with torch.no_grad():
        return roll(q, fold.t["te"], greedy)


def value_positions(net, b):
    with torch.no_grad():
        H, prev, out = net(b["X"]), torch.zeros(len(b["r"])), []
        for t in range(H.shape[1]):
            v = H[:, t] - SCALE * b["c"][:, t, None] * (A3 - prev[:, None]).abs()
            prev = torch.where(b["ok"][:, t] > 0, A3[v.argmax(1)], prev)
            out.append(prev)
        return torch.stack(out, 1)


def fqi(fold, seed, epochs=15, lr=1e-3):
    """fitted Q with what is known put in: prices do not react to us, so every action of every step is scored, and the cost is exact, not learned"""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mk = lambda: nn.Sequential(nn.Linear(fold.F, HID), nn.Tanh(), nn.Linear(HID, 3))  # noqa: E731
    q, tg = mk(), mk()
    nn.init.zeros_(q[2].weight), nn.init.zeros_(q[2].bias)
    tg.load_state_dict(q.state_dict())
    opt = torch.optim.AdamW(q.parameters(), lr, weight_decay=1e-3)
    days, step = 16, 0
    D = (A3[:, None] - A3[None, :]).abs()  # held a, next a'
    for _ in range(epochs):
        for b in fold.batches(days, rng):
            with torch.no_grad():
                H = tg(b["X"])
                nx = (H[:, 1:, None, :] - SCALE * b["c"][:, 1:-1, None, None] * D).max(-1).values
                nx = torch.where(b["ok"][:, 1:, None] > 0, nx, H[:, 1:])
                nx = torch.cat([nx, (-SCALE * b["c"][:, -1:, None] * A3.abs())], 1)
                g = b["r"][..., None] * A3
                y = SCALE * (g - 0.5 * LAM * g**2 - b["n"][..., None] * A3.abs()) + GAMMA * nx
            loss = (((q(b["X"]) - y) ** 2).mean(-1) * b["ok"]).sum() / b["ok"].sum()
            opt.zero_grad(), loss.backward()
            opt.step()
            step += 1
            if step % 25 == 0:
                tg.load_state_dict(q.state_dict())
    return value_positions(q, fold.t["te"])


# ---------------------------------------------------------------- supervised twins: forecast, then a no-trade band set by the cost
def labels(b, hs):
    """mean return of each step over the next h steps (cut at the end of the episode) and the number of steps"""
    T = b["r"].shape[1]
    cs = torch.cat([torch.zeros(len(b["r"]), 1), b["r"].cumsum(1)], 1)
    y, k = [], []
    for h in hs:
        e = torch.clamp(torch.arange(T) + h, max=T)
        n = (e - torch.arange(T)).float()
        y.append((cs[:, e] - cs[:, :-1]) / n), k.append(n)
    return torch.stack(y, -1), torch.stack(k, -1)


def band(b, f):
    """f [N, T, H] forecast of the summed return over each horizon. Enter when one horizon pays the round trip, leave when none agrees with the position."""
    prev, out = torch.zeros(len(f)), []
    for t in range(f.shape[1]):
        hi, lo, rt = f[:, t].max(1).values, f[:, t].min(1).values, 2 * b["c"][:, t]
        a = torch.where(((prev > 0) & (hi < 0)) | ((prev < 0) & (lo > 0)), torch.zeros_like(prev), prev)
        up, dn = (hi > rt) & (hi >= -lo), (-lo > rt) & (-lo > hi)
        a = torch.where(up & (prev <= 0), torch.ones_like(a), torch.where(dn & (prev >= 0), -torch.ones_like(a), a))
        prev = torch.where(b["ok"][:, t] > 0, a, prev)
        out.append(prev)
    return torch.stack(out, 1)


def horizons(fold):
    return (8, fold.d.T) if fold.d.kind == "day" else (6, fold.d.T)


def ridge_fit(fold, idx=None, r2=0.001):
    b = fold.t["tr"] if idx is None else {k: v[idx] for k, v in fold.t["tr"].items()}
    y, k = labels(b, horizons(fold))
    w = b["ok"].reshape(-1).double()
    X, B = b["X"].reshape(-1, fold.F), []
    for j in range(y.shape[-1]):
        wj = w * k[:, j].repeat(len(b["r"])).double()  # var of a mean of n steps falls with n
        wj = wj * (w.sum() / wj.sum())
        G, q = torch.zeros(fold.F + 1, fold.F + 1, dtype=torch.double), torch.zeros(fold.F + 1, dtype=torch.double)
        for i in torch.arange(len(w)).split(50000):
            x = torch.cat([X[i], torch.ones(len(i), 1)], 1).double()
            G += x.T @ (x * wj[i, None])
            q += x.T @ (wj[i] * y[..., j].reshape(-1)[i].double())
        R = torch.eye(fold.F + 1, dtype=torch.double) * fold.F / r2  # prior: R2 of 0.1% for all inputs together
        R[-1, -1] = 0
        B.append(torch.linalg.solve(G + R, q))
    return torch.stack(B, 1).float(), k


def ridge_f(fold, part, B, k):
    X = fold.t[part]["X"]
    return (X @ B[:-1] + B[-1]) * k


def ridge(fold, seed):
    B, k = ridge_fit(fold)
    return band(fold.t["te"], ridge_f(fold, "te", B, k))


def mlp(fold, seed, epochs=15, lr=1e-3):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    hs = horizons(fold)
    net = nn.Sequential(nn.Linear(fold.F, HID), nn.Tanh(), nn.Linear(HID, len(hs)))
    nn.init.zeros_(net[2].weight), nn.init.zeros_(net[2].bias)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-3)
    y0, k = labels(fold.t["tr"], hs)
    sd = (y0 * k.sqrt()).std()
    for _ in range(epochs):
        for b in fold.batches(16, rng):
            y, _ = labels(b, hs)
            loss = ((((net(b["X"]) - y / sd * k.sqrt()) ** 2).mean(-1)) * b["ok"]).sum() / b["ok"].sum()
            opt.zero_grad(), loss.backward()
            opt.step()
    with torch.no_grad():
        return band(fold.t["te"], net(fold.t["te"]["X"]) * sd * k.sqrt())


# ---------------------------------------------------------------- hybrid: supervised forecast, direct RL only for the trading rule (5 inputs)
def hybrid(fold, seed):
    n, S = len(fold.t["tr"]["r"]), fold.d.S
    ep = np.arange(n) // S
    blk = ep * 5 // (ep.max() + 1)
    f = torch.zeros(n, fold.d.T, 2)
    for j in range(5):  # out-of-block forecasts, so that the rule does not trust an in-sample fit
        B, k = ridge_fit(fold, torch.from_numpy(np.flatnonzero(blk != j)))
        i = torch.from_numpy(np.flatnonzero(blk == j))
        f[i] = (fold.t["tr"]["X"][i] @ B[:-1] + B[-1]) * k
    B, k = ridge_fit(fold)
    sub = object.__new__(Fold)
    sub.d, sub.mu, sub.t = fold.d, fold.mu, {}
    sd = f.reshape(-1, 2).std(0) + 1e-6
    for part, ff in (("tr", f), ("te", ridge_f(fold, "te", B, k))):
        c = fold.t[part]["X"][..., -2:]
        sub.t[part] = {**fold.t[part], "X": torch.cat([(ff / sd).clamp(-4, 4), (ff / fold.t[part]["c"][:, :-1, None]).clamp(-4, 4), c], -1)}
    sub.F = 6
    return direct(sub, seed, hid=8)


# ---------------------------------------------------------------- what could be earned: dynamic programming with the planted model known
def oracle(fold):
    d, b = fold.d, fold.t["te"]
    g = np.linspace(-3.5, 3.5, 71)
    w = np.exp(-0.5 * g**2)
    phi = 0.5 ** (1 / 8) if fold.data == "fast" else 1.0
    if phi < 1:
        M = np.exp(-0.5 * ((g[None] - phi * g[:, None]) ** 2) / (1 - phi**2))
        M /= M.sum(1, keepdims=True)
    else:
        M = np.eye(len(g))
    a = A3.numpy()
    D = np.abs(a[:, None] - a[None])  # prev, new
    cm = np.median(d.c.reshape(-1, d.S, d.T + 1)[-len(b["r"]) // d.S:], 0)
    nm = np.median(d.night.reshape(-1, d.S, d.T)[-len(b["r"]) // d.S:], 0)
    ok = (d.ok.reshape(-1, d.S, d.T)[-len(b["r"]) // d.S:].mean(0)) > 0.5
    s_ = torch.from_numpy(fold.mu["te"] / fold.amp[None, None, :, None].astype(np.float32)).flatten(0, 2).numpy()
    pos = np.zeros(s_.shape, np.float32)
    for s in range(d.S):
        V = -np.repeat((np.abs(a) * cm[s, -1])[None], len(g), 0)
        pol = np.zeros((d.T, len(g), 3), int)
        for t in reversed(range(d.T)):
            H = fold.amp[s] * g[:, None] * a[None] - nm[s, t] * np.abs(a)[None] + (M @ V if t < d.T - 1 else V)
            Q = H[:, None, :] - cm[s, t] * D[None]
            pol[t] = Q.argmax(-1)
            V = Q.max(-1) if ok[s, t] else H
        q, i = np.arange(len(s_)) % d.S == s, np.clip(np.rint((s_ + 3.5) / 0.1).astype(int), 0, 70)
        prev = np.ones(q.sum(), int)
        for t in range(d.T):
            new = np.where(b["ok"].numpy()[q, t] > 0, pol[t][i[q, t], prev], prev)
            pos[q, t], prev = a[new], new
    return torch.from_numpy(pos)


METHODS = {"A_direct_linear": lambda f, s: direct(f, s, hid=0), "A_direct_mlp": direct, "B_dqn": dqn, "B_ppo": ppo, "B_fqi": fqi, "H_ridge_then_direct": hybrid,
           "S_ridge_band": ridge, "S_mlp_band": mlp}


def one_input(fold):
    """the same planted fold with only the signal, the cost and the time left as inputs: the learner is told which column matters"""
    sub = object.__new__(Fold)
    sub.d, sub.mu, sub.data, sub.F = fold.d, fold.mu, fold.data, 3
    sub.t = {k: {**v, "X": torch.cat([v["X"][..., :1], v["X"][..., -2:]], -1)} for k, v in fold.t.items()}
    return sub


ONE = {m + "_1in": (lambda f, s, g=METHODS[m]: g(one_input(f), s)) for m in ("A_direct_mlp", "B_ppo", "B_fqi", "S_ridge_band", "S_mlp_band")}  # planted data only, with --only


# ---------------------------------------------------------------- setting C: contextual bandit over three rules
def bandit_table(d: Data):
    """one line for each symbol and day: decision 08:00 New York, exit 16:00; the rule is the sign of the last 24 hours"""
    t0 = 28  # 18:00 + 14 h
    X = d.X[:, :, :, t0]
    ok = (d.ok[:, :, :, t0] > 0) & (X[..., 5] != 0)
    sg = np.sign(X[..., 5])
    r = d.r[:, :, :, t0:].sum(-1)
    c = d.c[:, :, :, t0] + d.c[:, :, :, -1]
    v = np.log(np.maximum(np.abs(X[..., 5]), 0.05))
    ctx = np.stack([np.ones_like(v), v, X[..., 11], X[..., 12], X[..., 13], X[..., 14]] + [X[..., NF_CONT + k] for k in range(5)], -1)
    ctx[..., 1:6] = np.clip(ctx[..., 1:6], -4, 4)
    return ctx, sg, r, c, ok


def bandit(d, tr, te, data, ic, seed, mode):
    """mode: ts = linear Thompson sampling, sees only the arm it played; ucb-free greedy twin: ridge = full information, trained once a year on the past"""
    rng = np.random.default_rng(1000 + seed)
    ctx, sg, r, c, ok = bandit_table(d)
    r, sg, mu = r.copy(), sg.copy(), np.zeros_like(r)
    if data != "real":
        for i in (tr, te):
            r[i] = shuffled(r, i, rng, data != "placebo")
    if data in ("fast", "slow"):  # momentum pays when the context column is high, reversal when it is low
        z = rng.standard_normal(r.shape[:2])[..., None] * np.ones(r.shape)
        ctx = np.concatenate([ctx, z[..., None]], -1)
        mu = ic * r[tr][ok[tr]].std() * z * sg
        r = r + mu
    F, pr = ctx.shape[-1], 11 / 0.001 / 1.0
    lam = np.eye(F) * pr * 0.02  # about 220 pseudo-days
    m = sg * r  # gross PnL of the momentum arm
    noise = m[tr][ok[tr]].std()
    act = np.zeros_like(r)
    if mode == "ridge":
        x, y = ctx[tr][ok[tr]], m[tr][ok[tr]]
        b = np.linalg.solve(x.T @ x + lam, x.T @ y)
        f = ctx[te] @ b
        act[te] = np.where(np.abs(f) > c[te], np.sign(f), 0)
    else:
        A = [lam.copy(), lam.copy()]  # momentum, reversal; staying flat is known to pay zero
        bb = [np.zeros(F), np.zeros(F)]
        for w in np.concatenate([tr, te]):
            for q in range(d.D):
                k = ok[w, q]
                if not k.any():
                    continue
                x = ctx[w, q][k]
                th = []
                for j in (0, 1):
                    S = np.linalg.inv(A[j])
                    th.append(rng.multivariate_normal(S @ bb[j], noise**2 * S))
                v = np.stack([x @ th[0] - c[w, q][k], x @ th[1] - c[w, q][k], np.zeros(len(x))], 1)
                a = v.argmax(1)
                act[w, q, k] = np.array([1, -1, 0])[a]
                for j, sn in ((0, 1), (1, -1)):
                    u = a == j
                    A[j] += x[u].T @ x[u]
                    bb[j] += x[u].T @ (sn * m[w, q][k][u])
    a, k = act[te], ok[te]
    g, cst = a * m[te] * k, np.abs(a) * c[te] * k
    n = (g - cst).mean(-1).ravel()
    sh = lambda x: float(x.mean() / x.std() * np.sqrt(252)) if x.std() > 1e-9 else 0.0  # noqa: E731
    o = dict(net=sh(n), gross=sh(g.mean(-1).ravel()), turn=float(2 * np.abs(a).mean()), expo=float(np.abs(a[k]).mean()), net_us=sh((g - cst)[..., 3:5].mean(-1).ravel()))
    if data in ("fast", "slow"):
        f = (sg * mu)[te]
        best = np.where(np.abs(f) > c[te], np.sign(f), 0) * k
        o["e_net"] = float((a * f * k - cst).mean())
        o["oracle"] = float((best * f - np.abs(best) * c[te]).mean())
    return o, n


# ---------------------------------------------------------------- setting D: exits only
class Exits:
    """entries at 03:00 and 10:00 New York in the direction of the last 24 hours, at most 12 steps (6 hours); state adds open, best and worst PnL of the trade"""

    def __init__(self, fold: Fold, seed, random_side):
        rng = np.random.default_rng(7000 + seed)
        self.K, self.p = 12, {}
        for part in ("tr", "te"):
            b, out = fold.t[part], []
            for e in (18, 32):
                rr, X = b["r"][:, e:e + 12], b["X"][:, e:e + 12]
                nsig = int(fold.data in ("fast", "slow"))
                sd = torch.sign(X[:, 0, nsig + 5])
                if random_side:
                    sd = torch.from_numpy(rng.choice([-1.0, 1.0], len(rr)).astype(np.float32))
                own = rr * sd[:, None]
                cum = torch.cat([torch.zeros(len(rr), 1), own.cumsum(1)[:, :-1]], 1)
                st = torch.stack([cum, cum.cummax(1).values, cum.cummin(1).values, torch.arange(12).expand(len(rr), 12) / 12.0], -1)
                Z = torch.cat([st, X * sd[:, None, None], X[..., nsig + 11:]], -1)  # signed and unsigned inputs
                mu = torch.from_numpy(fold.mu[part]).flatten(0, 2)[:, e:e + 12] * sd[:, None] if fold.mu else torch.zeros_like(own)
                sig = X[:, :, 0] * sd[:, None] if nsig else torch.zeros_like(own)
                out.append(dict(Z=Z, r=own, c=b["c"][:, e:e + 13], ok=(b["ok"][:, e:e + 12] > 0), use=b["ok"][:, e] > 0, day=torch.arange(len(rr)) // fold.d.S, mu=mu, s=sig,
                                sym=torch.arange(len(rr)) % fold.d.S))
            q = {k: torch.cat([o[k] for o in out]) for k in out[0]}
            u = q.pop("use") & (q["r"].abs().sum(1) > 0)
            self.p[part] = {k: v[u] for k, v in q.items()}
        self.ndays = len(fold.t["te"]["r"]) // fold.d.S
        self.fold = fold

    def pay(self, stop, part="te", key="r"):
        """stop[N, 12] bool at the start of each step (step 0 cannot stop) -> gross, cost, steps held"""
        b = self.p[part]
        s = stop & b["ok"]
        s[:, 0] = False
        alive = 1 - (s.float().cumsum(1) > 0).float()
        n = alive.sum(1).long()
        return (alive * b[key]).sum(1), b["c"][:, 0] + b["c"].gather(1, n[:, None])[:, 0], n.float()


def ex_net(F, out=1):
    q = nn.Sequential(nn.Linear(F, HID), nn.Tanh(), nn.Linear(HID, out))
    nn.init.zeros_(q[2].weight), nn.init.zeros_(q[2].bias)
    return q


def ex_train(E, seed, kind, epochs=20):
    """pg: exact gradient of the expected PnL of a soft stopping rule; fqi: value of going on, bootstrapped; mlp: regression on the remaining return to the time limit"""
    torch.manual_seed(seed)
    b = E.p["tr"]
    q = ex_net(b["Z"].shape[-1])
    tg = ex_net(b["Z"].shape[-1])
    opt = torch.optim.AdamW(q.parameters(), 1e-3, weight_decay=1e-3)
    if kind == "pg":
        nn.init.constant_(q[2].bias, -3.0)
    step = 0
    for _ in range(epochs):
        for i in torch.randperm(len(b["r"])).split(256):
            z, r, c, ok = b["Z"][i], b["r"][i], b["c"][i], b["ok"][i]
            if kind == "pg":
                h = torch.sigmoid(q(z)[..., 0]) * ok
                h = torch.cat([torch.zeros(len(i), 1), h[:, 1:]], 1)
                al = torch.cumprod(1 - h, 1)
                pay = (al * r).sum(1) - (torch.cat([torch.ones(len(i), 1), al[:, :-1]], 1) * h * c[:, :-1]).sum(1) - al[:, -1] * c[:, -1]
                loss = -(pay.mean() - 0.5 * LAM * pay.var())
            else:
                if kind == "fqi":
                    with torch.no_grad():
                        v = tg(z)[..., 0] / SCALE
                        nx = torch.where(ok[:, 1:], torch.maximum(v[:, 1:], -c[:, 1:-1]), v[:, 1:])
                        y = r + torch.cat([nx, -c[:, -1:]], 1)
                else:
                    y = r.flip(1).cumsum(1).flip(1) - c[:, -1:]
                loss = ((q(z)[..., 0] - SCALE * y) ** 2).mean()
            opt.zero_grad(), loss.backward()
            opt.step()
            step += 1
            if step % 50 == 0:
                tg.load_state_dict(q.state_dict())
    with torch.no_grad():
        o = q(E.p["te"]["Z"])[..., 0]
        return o > 0 if kind == "pg" else o / SCALE < -E.p["te"]["c"][:, :-1]


def ex_ridge(E):
    b = E.p["tr"]
    X = torch.cat([b["Z"].reshape(-1, b["Z"].shape[-1]), torch.ones(b["r"].numel(), 1)], 1).double()
    y = (b["r"].flip(1).cumsum(1).flip(1) - b["c"][:, -1:]).reshape(-1).double()
    R = torch.eye(X.shape[1], dtype=torch.double) * X.shape[1] / 0.001
    R[-1, -1] = 0
    B = torch.linalg.solve(X.T @ X + R, X.T @ y).float()
    t = E.p["te"]
    return t["Z"] @ B[:-1] + B[-1] < -t["c"][:, :-1]


def ex_oracle(E):
    """optimal stopping with the planted AR(1) known"""
    g = np.linspace(-3.5, 3.5, 71)
    phi = 0.5 ** (1 / 8) if E.fold.data == "fast" else 1.0
    M = np.exp(-0.5 * ((g[None] - phi * g[:, None]) ** 2) / max(1 - phi**2, 1e-9))
    M /= M.sum(1, keepdims=True)
    t = E.p["te"]
    stop = torch.zeros_like(t["ok"])
    for s in range(E.fold.d.S):
        k = t["sym"] == s
        cm = t["c"][k].median(0).values.numpy()
        V = np.full(len(g), -cm[-1])
        i = np.clip(np.rint((t["s"][k].numpy() + 3.5) / 0.1).astype(int), 0, 70)
        out = np.zeros(i.shape, bool)
        for h in reversed(range(12)):
            go = E.fold.amp[s] * g + (M @ V if h < 11 else V)
            out[:, h] = (go < -cm[h])[i[:, h]]
            V = np.maximum(go, -cm[h])
        stop[k] = torch.from_numpy(out)
    return stop


def ex_summary(E, stop, seed):
    g, c, n = E.pay(stop)
    h0, c0, _ = E.pay(torch.zeros_like(stop))
    d = E.p["te"]["day"]
    day = lambda x: torch.zeros(E.ndays).index_add_(0, d, x).double().numpy() / 6  # noqa: E731
    sh = lambda x: float(x.mean() / x.std() * np.sqrt(252)) if x.std() > 1e-9 else 0.0  # noqa: E731
    rng = torch.Generator().manual_seed(seed)  # the same holding times dealt to other trades
    nr = n[torch.randperm(len(n), generator=rng)].long()
    al = (torch.arange(12)[None] < nr[:, None]).float()
    rnd = (al * E.p["te"]["r"]).sum(1) - E.p["te"]["c"][:, 0] - E.p["te"]["c"].gather(1, nr[:, None])[:, 0]
    diff = day(g - c) - day(h0 - c0)
    o = dict(net=sh(day(g - c)), gross=sh(day(g)), hold=float(n.mean() / 2), trade_net=float((g - c).mean()), fixed=sh(day(h0 - c0)), fixed_trade=float((h0 - c0).mean()),
             random=sh(day(rnd)), random_trade=float(rnd.mean()), t_vs_fixed=float(diff.mean() / (diff.std() + 1e-12) * np.sqrt(len(diff))), sd=float(day(g - c).std()), sd_fixed=float(day(h0 - c0).std()))
    if E.fold.mu:
        eg, ec, _ = E.pay(stop, key="mu")
        f0, fc, _ = E.pay(torch.zeros_like(stop), key="mu")
        o["e_gain"] = float((eg - ec - f0 + fc).mean())
    return o


# ---------------------------------------------------------------- jobs
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("panel"), ap.add_argument("--daily"), ap.add_argument("--job", default="day"), ap.add_argument("--data", default="real")
    ap.add_argument("--seeds", type=int, default=5), ap.add_argument("--only"), ap.add_argument("--years", default="2014,2015,2016"), ap.add_argument("--ics", default="0.02,0.05,0.10")
    ap.add_argument("--ledger", default=str(HERE / "ledger.jsonl")), ap.add_argument("--mult", type=int, default=1), ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    led = Path(a.ledger)
    lines = [json.loads(x) for x in led.read_text().splitlines()] if led.exists() else []
    if a.job == "table":
        return table(lines)
    tag = a.data + (f"_x{a.mult}" if a.mult > 1 else "")
    done = {(x["job"], x["data"], x["ic"], x["method"], str(x["test"]), x["seed"]) for x in lines}
    P = L.load(a.panel)
    d = Data(P, a.daily or Path(a.panel) / "daily", "week" if a.job == "week" else "day")
    print("data", d.X.shape, "share of steps with a quote", d.ok.mean((0, 1, 3)).round(2), "median cost of one side, sig", np.median(d.c, (0, 1, 3)).round(4), flush=True)
    planted = a.data in ("fast", "slow")
    ics = [float(x) for x in a.ics.split(",")] if planted else [0.0]
    tests = [("2015-2016", 2015, 2016)] if planted else [(y, int(y), int(y)) for y in a.years.split(",")]

    def log(**k):
        with led.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({x: round(v, 5) if isinstance(v, float) else v for x, v in k.items()}) + "\n")
        print({x: (round(v, 3) if isinstance(v, float) else v) for x, v in k.items() if x not in ("pnl", "pnl_g")}, flush=True)

    for ic in ics:
        for name, y0, y1 in tests:
            tr, te = d.split(y0, y1)
            for seed in range(a.seeds):
                key = lambda m: (a.job, tag, ic, m, str(name), seed)  # noqa: E731, B023
                base = dict(job=a.job, data=tag, ic=ic, test=str(name), seed=seed)
                if a.job == "bandit":
                    for m in ("C_thompson", "C_ridge_rule"):
                        if key(m) not in done:
                            o, n = bandit(d, tr, te, a.data, ic, seed, "ts" if m == "C_thompson" else "ridge")
                            log(method=m, **base, **o)
                    continue
                fold = Fold(d, tr, te, a.data, ic, seed, a.mult)
                if a.job == "exits":
                    E = Exits(fold, seed, planted)
                    todo = {"D_policy_gradient": lambda: ex_train(E, seed, "pg"), "D_fqi": lambda: ex_train(E, seed, "fqi"), "D_mlp_forecast": lambda: ex_train(E, seed, "mlp"),
                            "D_ridge_forecast": lambda: ex_ridge(E), "D_stop_loss_half_sigma": lambda: E.p["te"]["Z"][..., 0] < -0.5}
                    if planted:
                        todo["oracle"] = lambda: ex_oracle(E)
                    for m, f in todo.items():
                        if key(m) not in done:
                            log(method=m, **base, **ex_summary(E, f(), seed))
                    continue
                if planted and key("oracle") not in done:
                    log(method="oracle", **base, **summary(fold, oracle(fold))[0])
                for m in (a.only.split(",") if a.only else METHODS):
                    if key(m) in done or (m == "S_ridge_band" and a.data == "real" and seed):
                        continue
                    t = time.time()
                    o, n, g = summary(fold, {**METHODS, **ONE}[m](fold, seed))
                    log(method=m, **base, **o, sec=time.time() - t, pnl=[round(float(x), 4) for x in n], pnl_g=[round(float(x), 4) for x in g])
                if a.smoke:
                    return print("peak MB", round(__import__("psutil").Process().memory_info().peak_wset / 2**20) if __import__("importlib").util.find_spec("psutil") else "?")


def table(lines):
    import statistics as st
    ann = {"day": 252, "week": 52}
    key = {}
    for x in lines:
        key.setdefault((x["job"], x["data"], x["ic"], x["method"]), []).append(x)
    for k, v in sorted(key.items()):
        seeds = sorted({x["seed"] for x in v})
        f = lambda c: [st.mean([x[c] for x in v if x["seed"] == s]) for s in seeds]  # noqa: E731, B023
        o = [f"{k[0]:6s} {k[1]:7s} {k[2]:.2f} {k[3]:24s}"]
        if "pnl" in v[0] and k[1] in ("real", "placebo"):
            for c, tag in (("pnl_g", "gross"), ("pnl", "net")):
                p = [np.concatenate([x[c] for x in sorted((z for z in v if z["seed"] == s), key=lambda z: z["test"])]) for s in seeds]
                q = [float(z.mean() / z.std() * np.sqrt(ann[k[0]])) if z.std() > 0 else 0.0 for z in p]
                o.append(f"{tag} {np.mean(q):+.2f} sd {np.std(q, ddof=1) if len(q) > 1 else 0:.2f} [{min(q):+.2f},{max(q):+.2f}]")
            for y in sorted({x["test"] for x in v}):
                o.append(f"{y} {np.mean([x['net'] for x in v if x['test'] == y]):+.2f}")
            us = [np.mean([x["net_us"] for x in v if x["seed"] == s and x["test"] in ("2015", "2016")] or [0.0]) for s in seeds]
            o.append(f"US1516 {np.mean(us):+.2f} sd {np.std(us):.2f} pnl {252 * np.mean(f('mean_net')):+.1f} sig/yr turn {np.mean(f('turn')):.2f} expo {np.mean(f('expo')):.2f} sec {np.mean(f('sec')):.0f}")
        else:
            for c in ("net", "gross", "turn", "expo", "hold", "fixed", "random", "trade_net", "fixed_trade", "random_trade", "t_vs_fixed", "e_net", "oracle", "e_gain"):
                if c in v[0]:
                    q = f(c)
                    o.append(f"{c} {np.mean(q):+.4f} sd {np.std(q, ddof=1) if len(q) > 1 else 0:.4f}" if c[:2] in ("e_", "or", "tr", "fi", "ra") else f"{c} {np.mean(q):+.2f} sd {np.std(q, ddof=1) if len(q) > 1 else 0:.2f}")
            if k[1][:4] in ("fast", "slow"):
                orc = {x["seed"]: x for x in key.get((*k[:3], "oracle"), [])}
                c = "e_gain" if k[0] == "exits" else "e_net"
                q = [x[c] / (orc[x["seed"]][c] if orc else x["oracle"]) for x in v if (not orc or x["seed"] in orc)]
                o.append(f"RECOVERED {np.mean(q):+.0%} sd {np.std(q, ddof=1) if len(q) > 1 else 0:.0%}")
        print(" | ".join(o))


if __name__ == "__main__":
    main()
