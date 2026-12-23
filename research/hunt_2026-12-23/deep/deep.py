"""
Deep sequence models against ridge on intraday direction and volatility. Walk-forward, blind panel.

    python deep.py PANEL run   --task dir|vol|lin:0.05|nl:0.05 --models ridge,mlp,gru,tcn,tfm,tfmp --years 2014,2015,2016 --seeds 0,1,2 --out DIR
    python deep.py PANEL score --models ... --years ... --out DIR            (direction: feature_lab.score, writes DIR/ledger.jsonl)
    python deep.py PANEL vol   --models har,ridge,... --years ... --out DIR   (volatility: out-of-sample R2 and a weekly loss-difference test against har)
    python deep.py PANEL plant --models ... --years 2016 --out DIR            (recovery of planted signals)
    python deep.py PANEL compare --models ridge,tfm,... --years ... --out DIR (is the first model beaten? errors from whole weeks)
    python deep.py PANEL causal                                              (inputs do not change when later data is removed)

Held-back check, once (models with --models ridge,mlp take a minute, tfm and gru 5 minutes for each year and seed; about 1.4 GB on a panel to 2019):
    deep.py PANEL_2019 run   --task dir --models ridge,mlp,tfm --years 2017,2018,2019 --out X
    deep.py PANEL_2019 score --models ridge,mlp,tfm --years 2017,2018,2019 --out X
    deep.py PANEL_2019 run   --task vol --models har,hars,mlp,gru --years 2017,2018,2019 --seeds 0,1 --out X
    deep.py PANEL_2019 vol   --models hars,mlp,gru,hars+gru --years 2017,2018,2019 --seeds 0,1 --out X   (needs har in X)

Decisions: every 30 minutes 02:00-15:30 New York, 9 symbols. Sequence: 96 bars of 15 minutes (one trading day), 10 channels. Everything is causal.
Fit: all rows before the test year minus 7 days; the last 15% of them (after a 7-day gap) stop the training and choose the ridge penalty. No refit.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, "D:/Projects/golden-forest/golden-forest-extracted/src")
from goldenforest import feature_lab as L  # noqa: E402

OWN = ["EURUSD", "USDJPY", "GBPUSD", "AUDUSD", "XAUUSD", "USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD", "DEUIDXEUR"]
CTX = ["EURUSD", "USDJPY", "XAUUSD", "USA500IDXUSD"]
HOLD = [60, 240, "1d"]
LINEAR = ("ridge", "har", "hars")  # hars: HAR fitted for each symbol with a dummy for every half hour
T, DAY = 96, 288
CH = ["ret", "lrv", "lrng", "miss"] + ["c_" + c for c in CTX] + ["sin", "cos"]


# ---------------------------------------------------------------- inputs
def ffill(x: np.ndarray) -> np.ndarray:
    k = np.where(np.isfinite(x), np.arange(len(x)), 0)
    return x[np.maximum.accumulate(k)]


def tsum(x: np.ndarray, n: int) -> np.ndarray:
    c = np.concatenate([[0.0], np.cumsum(np.nan_to_num(x), dtype=float)])
    return c[1:] - c[np.maximum(np.arange(len(x)) + 1 - n, 0)]


def mean_rv(rv: np.ndarray, n: int) -> np.ndarray:
    m = tsum(np.isfinite(rv), n)
    return np.where(m >= max(1, 0.2 * n) if n <= DAY else m >= 0.1 * n, tsum(rv, n) / np.maximum(m, 1), np.nan)


class Data:
    """Bars of 15 minutes for the sequences, a static vector for each decision, targets."""

    def __init__(self, P: L.Panel):
        assert P.slot[0] == 0
        n = len(P.t) // 3 * 3
        self.P = P
        b, K = n // 3, len(OWN)
        end = np.arange(b) * 3 + 2  # rows of the 15-minute ends
        ret, lrv, lrng, miss = (np.zeros((b, K), np.float32) for _ in range(4))
        ang = 2 * np.pi * P.minute[end] / 1440
        self.clock = np.stack([np.sin(ang), np.cos(ang)], 1).astype(np.float32)
        dec = np.flatnonzero((P.minute[:n] % 30 == 0) & (P.minute[:n] >= 120) & (P.minute[:n] <= 930))
        I, S, X = [], [], []
        for j, sym in enumerate(OWN):
            c = P.s(sym)
            raw, sig = P.mid(sym)[:n], P.f["sig"][:n, c].astype(float)
            rv = P.f["rv"][:n, c].astype(float)
            m = np.log(ffill(raw))
            u = sig / np.sqrt(96)
            with np.errstate(all="ignore"):
                r5 = np.r_[0.0, np.diff(m)] / (sig / np.sqrt(DAY))
                e = end
                ret[:, j] = np.clip(np.nan_to_num(np.r_[0.0, np.diff(m[e])] / u[e]), -8, 8)
                q = rv.reshape(-1, 3)
                cnt = np.isfinite(q).sum(1)
                lrv[:, j] = np.clip(np.nan_to_num(np.log(np.maximum(np.nansum(q, 1) * 3 / np.maximum(cnt, 1), 1e-12) / u[e] ** 2)) * (cnt > 0), -5, 5)
                hi, lo = np.fmax.reduce(P.f["hi"][:n, c].reshape(-1, 3), 1), np.fmin.reduce(P.f["lo"][:n, c].reshape(-1, 3), 1)
                lrng[:, j] = np.clip(np.nan_to_num(np.log(np.log(hi / lo) / u[e] + 0.1)), -3, 3)
                miss[:, j] = cnt == 0
                # static vector: vol part (HAR), long returns, lag blocks
                s2 = sig**2 / DAY
                har = [np.log(np.maximum(mean_rv(rv, k), 1e-13) / s2) for k in (12, 48, DAY, 5 * DAY, 20 * DAY)]
                f48 = np.log(np.maximum(mean_rv(rv, 48), 1e-13))  # window ending at the row
                # same clock window that starts now, on the last 20 days: ends at row + 48 - 288 d
                past = np.stack([np.r_[np.full(DAY * d - 48, np.nan), f48[: n - (DAY * d - 48)]] for d in range(1, 21)])
                seas = np.nanmean(np.where(np.isfinite(past), past, np.nan), 0) - np.log(s2)
                del past
                back = lambda k: np.r_[np.full(k, m[0]), m[: n - k]] if k else m  # noqa: E731
                blk = lambda a, z: (back(a) - back(z)) / (sig * np.sqrt((z - a) / DAY))  # noqa: E731
                long = [blk(0, 2 * DAY), blk(0, 5 * DAY), blk(0, 20 * DAY)]
                lags = [np.r_[np.zeros(k), r5[: n - k]] for k in range(3)] + [blk(a, z) for a, z in
                        ((3, 6), (6, 9), (9, 12), (0, 12), (12, 24), (24, 48), (48, 96), (96, 192), (192, 288), (0, 48), (0, 288))]
            ok = np.isfinite(raw[dec]) & np.isfinite(sig[dec]) & np.isfinite(P.f["bid1"][dec, c]) & np.isfinite(P.f["ask1"][dec, c])
            i = dec[ok & (dec >= 20 * DAY)]
            I.append(i)
            S.append(np.full(len(i), j))
            X.append(np.stack([a[i] for a in har + [seas] + long + lags], 1).astype(np.float32))
        self.nhar, self.nlong = 6, 3
        self.i, self.j, X = np.concatenate(I), np.concatenate(S), np.concatenate(X)
        self.ret, self.lrv, self.lrng, self.miss = ret, lrv, lrng, miss
        self.cx = [OWN.index(c) for c in CTX]
        # context returns over 1 h, 4 h, 24 h
        cr = np.cumsum(np.vstack([np.zeros((1, K)), ret]), 0)
        m = (self.i + 1) // 3 - 1
        C = np.concatenate([(cr[m + 1] - cr[m + 1 - k])[:, self.cx] / np.sqrt(k) for k in (4, 16, 96)], 1)
        o = np.argsort(self.i, kind="stable")
        self.i, self.j, self.m = self.i[o], self.j[o], m[o]
        ang = 2 * np.pi * P.minute[self.i] / 1440
        dow = P.slot[self.i] // DAY
        cal = np.stack([np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang)] + [dow == d for d in range(5)], 1)
        one = self.j[:, None] == np.arange(K)
        X = np.clip(np.nan_to_num(X[o]), -8, 8)
        # static: [har 6 | cal 9 | long 3 | lags 14 | ctx 12 | symbol 9]
        self.X = np.concatenate([X[:, :6], cal, X[:, 6:9], X[:, 9:], np.clip(C[o], -8, 8), one], 1).astype(np.float32)
        self.cols = {"har": np.r_[0:15, self.X.shape[1] - K: self.X.shape[1]], "deep": np.r_[0:18], "all": np.r_[0: self.X.shape[1]]}
        self.s = np.array([P.s(x) for x in OWN])[self.j]
        self.date = P.date[self.i]

    def targets(self) -> None:
        self.z = np.stack([L.outcomes(self.P, self.i, self.s, h)["z"] for h in HOLD], 1)
        P, i = self.P, self.i
        self.lv = np.full(len(i), np.nan)
        same = L.exit_rows(P, i, 240)[0]
        for j, sym in enumerate(OWN):
            c = P.s(sym)
            rv, sig = P.f["rv"][:, c].astype(float), P.f["sig"][:, c].astype(float)
            cs, cn = np.r_[0.0, np.cumsum(np.nan_to_num(rv))], np.r_[0, np.cumsum(np.isfinite(rv))]
            k = (self.j == j) & (same >= 0)
            a, b = i[k] + 1, same[k] + 1
            m = cn[b] - cn[a]
            self.lv[k] = np.where(m >= 40, np.log(np.maximum((cs[b] - cs[a]) / np.maximum(m, 1), 1e-13) / (sig[i[k]] ** 2 / DAY)), np.nan)

    def plant(self, what: str) -> np.ndarray:
        """Unit-variance function of the own 15-minute bars of the sequence window."""
        out = np.zeros(len(self.i))
        for a in range(0, len(self.i), 20000):
            q = self.m[a: a + 20000, None] + np.arange(-31, 1)
            J = self.j[a: a + 20000, None]
            r = self.ret[q, J].astype(float)
            if what == "lin":  # fast minus slow average of returns
                k = np.arange(31, -1, -1)
                w = np.exp(-k / 4) / np.sum(np.exp(-k / 4)) - np.exp(-k / 16) / np.sum(np.exp(-k / 16))
                out[a: a + 20000] = r @ w
            elif what == "mix":  # smooth interaction: 4-hour return times the change of volatility
                v = self.lrv[q, J].astype(float)
                out[a: a + 20000] = np.clip(r[:, -16:].sum(1) / 4, -4, 4) * (v[:, 24:].mean(1) - v[:, :24].mean(1))
            else:  # direction of the largest bar of 8 hours: follow it when volatility is rising since, fade it when falling
                v = self.lrv[q, J].astype(float)
                k = np.argmax(np.abs(r), 1)
                out[a: a + 20000] = np.sign(r[np.arange(len(r)), k]) * np.sign(v[:, 24:].mean(1) - v[:, :24].mean(1))
        return np.clip(out / np.sqrt(np.mean(out**2)), -3, 3)

    def seq(self, k: np.ndarray, norm: np.ndarray) -> torch.Tensor:
        q, J = self.m[k, None] + np.arange(1 - T, 1), self.j[k, None]
        x = np.concatenate([np.stack([self.ret[q, J], self.lrv[q, J], self.lrng[q, J], self.miss[q, J]], 2),
                            self.ret[q][:, :, self.cx], self.clock[q]], 2)
        return torch.from_numpy((x - norm[0]) / norm[1])


# ---------------------------------------------------------------- models (one fixed configuration each)
class Drop(nn.Module):
    """Dropout with one mask for the whole sequence (feature axis last) and its own generator: fast on a CPU and repeatable when two fits run side by side."""

    def __init__(self, p, g):
        super().__init__()
        self.p, self.g = p, g

    def forward(self, x):
        if not self.training:
            return x
        m = torch.rand((x.shape[0],) + (1,) * (x.dim() - 2) + (x.shape[-1],), generator=self.g) >= self.p
        return x * m / (1 - self.p)


class MLP(nn.Module):
    seq = False

    def __init__(self, nx, nout, g):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(nx, 64), nn.GELU(), Drop(0.2, g), nn.Linear(64, 64), nn.GELU(), Drop(0.2, g), nn.Linear(64, nout))

    def forward(self, x, u, j):
        return self.f(u)


class Seq(nn.Module):
    """encoder -> vector of size d; joined with the static vector and a symbol embedding."""
    seq = True

    def __init__(self, enc, d, nx, nout, g):
        super().__init__()
        self.enc, self.emb = enc, nn.Embedding(len(OWN), 8)
        self.head = nn.Sequential(nn.Linear(d + nx + 8, 64), nn.GELU(), Drop(0.2, g), nn.Linear(64, nout))

    def forward(self, x, u, j):
        return self.head(torch.cat([self.enc(x), u, self.emb(j)], 1))


class GRU(nn.Module):
    def __init__(self, c, g, d=48):
        super().__init__()
        self.g, self.d = nn.GRU(c, d, batch_first=True), Drop(0.2, g)

    def forward(self, x):
        return self.d(self.g(x)[1][0])


class TCN(nn.Module):
    """Six causal residual blocks, kernel 3, dilation 1 to 32: sees 127 bars."""

    def __init__(self, c, g, d=32):
        super().__init__()
        self.inp, self.k = nn.Linear(c, d), (1, 2, 4, 8, 16, 32)
        self.n = nn.ModuleList(nn.LayerNorm(d) for _ in self.k)
        self.a = nn.ModuleList(nn.Linear(3 * d, d) for _ in self.k)
        self.b = nn.ModuleList(nn.Linear(d, d) for _ in self.k)
        self.d = Drop(0.1, g)

    def forward(self, x):
        h = self.inp(x)
        for k, n, a, b in zip(self.k, self.n, self.a, self.b):
            p = nn.functional.pad(n(h), (0, 0, 2 * k, 0))
            h = h + self.d(b(nn.functional.gelu(a(torch.cat([p[:, 2 * k:], p[:, k:-k], p[:, :-2 * k]], 2)))))
        return h[:, -1]


class Block(nn.Module):
    def __init__(self, d, g):
        super().__init__()
        self.n1, self.qkv, self.o = nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.f, self.d = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)), Drop(0.2, g)

    def forward(self, h):
        b, t, d = h.shape
        q, k, v = self.qkv(self.n1(h)).view(b, t, 3, 4, d // 4).permute(2, 0, 3, 1, 4)
        h = h + self.d(self.o(nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, d)))
        return h + self.d(self.f(h))


class Patch(nn.Module):
    """Patches of 8 bars (2 hours), step 4, 23 tokens; three pre-norm encoder blocks, 4 heads; mean of the tokens plus the last token."""

    def __init__(self, c, g, d=48, layers=3):
        super().__init__()
        self.c, self.inp = c, nn.Linear(8 * c, d)
        self.pos = nn.Parameter(torch.randn(23, d) * 0.02)
        self.enc = nn.Sequential(*[Block(d, g) for _ in range(layers)], nn.LayerNorm(d))
        self.mask, self.rec = nn.Parameter(torch.zeros(d)), nn.Linear(d, 8 * c)

    def tokens(self, x, hide=None):
        p = x.unfold(1, 8, 4).flatten(2)
        h = self.inp(p)
        if hide is not None:
            h = torch.where(hide[..., None], self.mask, h)
        return p, self.enc(h + self.pos)

    def forward(self, x):
        h = self.tokens(x)[1]
        return h.mean(1) + h[:, -1]


LOCK = threading.Lock()


def make(name, seed, nseq, nout):
    with LOCK:
        torch.manual_seed(seed)
        g, c = torch.Generator().manual_seed(seed), len(CH)
        if name == "mlp":
            return MLP(nseq, nout, g)
        e, d = {"gru": (GRU, 48), "tcn": (TCN, 32), "tfm": (Patch, 48), "tfmp": (Patch, 48)}[name]
        return Seq(e(c, g), d, nseq, nout, g)


# ---------------------------------------------------------------- fit
BATCH, STEPS, EPOCHS, PATIENCE = 256, 128, 20, 4  # an "epoch" is 32,768 random rows


def ridge(A, Y, Av, Yv):
    G, b, best = A.T @ A, A.T @ Y, None
    for lam in 10.0 ** np.arange(-4, 2.5, 0.5):
        w = np.linalg.solve(G + lam * len(A) * np.eye(A.shape[1]), b)
        e = np.mean((Yv - Av @ w) ** 2)
        if best is None or e < best[0]:
            best = (e, w, lam)
    return best[1], best[2]


def split(D, year):
    end = np.datetime64(f"{year}-01-01") - 7
    fit = D.date < end
    days = np.unique(D.date[fit])
    c = days[int(0.85 * len(days))]
    return fit & (D.date < c - 7), fit & (D.date >= c), D.date.astype("datetime64[Y]").astype(int) + 1970 == year


def predict(net, D, k, U, norm):
    net.eval()
    with torch.no_grad():
        return np.concatenate([net(D.seq(q, norm) if net.seq else None, torch.from_numpy(U[q]), torch.from_numpy(D.j[q])).numpy()
                               for q in np.array_split(k, max(1, len(k) // 2048))])


def pretrain(net, D, last, norm, rng, steps=1000):
    """Masked patches (40%) on every half hour before the test year minus 7 days; the loss is on hidden returns, volatility and range."""
    k = np.flatnonzero(D.date < last)
    opt = torch.optim.AdamW(net.enc.parameters(), 1e-3, weight_decay=0.01)
    use = torch.zeros(8, len(CH))
    use[:, [0, 1, 2, 4, 5, 6, 7]] = 1
    use, tot = use.flatten(), []
    for _ in range(steps):
        x = D.seq(rng.choice(k, 256), norm)
        # hide blocks: patches overlap by half, so neighbours of a hidden patch would show half of it
        h0 = torch.from_numpy(np.repeat(rng.random((len(x), 8)) < 0.4, 3, 1)[:, :23])
        p, h = net.enc.tokens(x, h0)
        loss = (((net.enc.rec(h) - p) ** 2 * use).sum(2) * h0).sum() / (h0.sum() * use.sum())
        opt.zero_grad()
        loss.backward()
        opt.step()
        tot.append(loss.item())
    return float(np.mean(tot[:50])), float(np.mean(tot[-50:]))


def run(D, task, model, year, seed, out):
    torch.set_num_threads(1)
    f = out / "preds" / f"{task.replace(':', '_')}__{model}__{year}__{seed}.npz"
    if f.exists():
        return
    t0 = time.time()
    tr, va, te = split(D, year)
    if task == "dir":
        Y = D.z.copy()
    elif task == "vol":
        Y = D.lv[:, None].copy()
    else:
        what, a = task.split(":")
        a = float(a)
        S = D.plant(what)
        z = D.z[:, :1]
        z = np.clip(z / np.nanstd(np.clip(z[tr], -6, 6)), -6, 6)
        Y = np.sqrt(1 - a * a) * z + a * S[:, None]
    # per-symbol mean of the training rows is removed: a model must predict more than the drift
    mu = np.stack([np.nanmean(Y[tr & (D.j == j)], 0) for j in range(len(OWN))])
    Y = Y - mu[D.j]
    sd = np.nanstd(np.clip(Y[tr], -6, 6), 0)
    Y = np.clip(Y / sd, -5, 5)
    info = {}
    if model in LINEAR:
        U = D.X[:, D.cols["all" if model == "ridge" else "har"]].astype(float)
        if model == "hars":
            hh = D.P.minute[D.i] // 30
            U = np.concatenate([U[:, :6], U[:, 10:15], (hh[:, None] == np.arange(4, 32)).astype(float)], 1)
        a, b = U[tr].mean(0), U[tr].std(0) + 1e-6
        U = (U - a) / b
        pred, lams = np.zeros((te.sum(), Y.shape[1])), []
        for h in range(Y.shape[1]):
            for q in ([D.j == j for j in range(len(OWN))] if model == "hars" else [np.ones(len(D.j), bool)]):
                g, v = q & tr & np.isfinite(Y[:, h]), q & va & np.isfinite(Y[:, h])
                c = U[g].mean(0) if model == "hars" else 0.0
                w, lam = ridge(U[g] - c, Y[g, h], U[v] - c, Y[v, h])
                pred[q[te], h] = (U[q & te] - c) @ w
                lams.append(float(lam))
        info["lam"] = lams
    else:
        rng = np.random.default_rng(seed)
        U = D.X[:, D.cols["all" if model == "mlp" else "deep"]]
        a, b = U[tr].mean(0), U[tr].std(0) + 1e-6
        U = np.clip((U - a) / b, -6, 6)
        norm = np.zeros((2, len(CH)), np.float32)
        norm[1] = 1
        q = D.seq(np.flatnonzero(tr)[:: 50], norm).numpy()
        norm[0, 1:3], norm[1, 1:3] = q[:, :, 1:3].mean((0, 1)), q[:, :, 1:3].std((0, 1))
        net = make(model, seed, U.shape[1], Y.shape[1])
        info["params"] = sum(p.numel() for p in net.parameters())
        if model == "tfmp":
            info["pre"] = pretrain(net, D, np.datetime64(f"{year}-01-01") - 7, norm, rng)
        opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.01)
        Yt = torch.from_numpy(np.nan_to_num(Y).astype(np.float32))
        W = torch.from_numpy(np.isfinite(Y).astype(np.float32))
        any_ = np.isfinite(Y).any(1)
        ktr, kva, kte = np.flatnonzero(tr & any_), np.flatnonzero(va & any_), np.flatnonzero(te)
        kva = kva[:: max(1, len(kva) // 20000)]
        vy, vw = Yt[kva].numpy(), W[kva].numpy()
        vloss = lambda p: float(((p - vy) ** 2 * vw).sum() / vw.sum())  # noqa: E731
        best, state, bad, step, hist = vloss(0 * vy), None, 0, 0, []
        zero = best
        best = np.inf
        for ep in range(EPOCHS):
            net.train()
            pick, tl = rng.choice(ktr, STEPS * BATCH, replace=len(ktr) < STEPS * BATCH), 0.0
            for q in pick.reshape(STEPS, BATCH):
                step += 1
                for g in opt.param_groups:
                    g["lr"] = 1e-3 * min(1.0, step / 200)
                p = net(D.seq(q, norm) if net.seq else None, torch.from_numpy(U[q]), torch.from_numpy(D.j[q]))
                loss = ((p - Yt[q]) ** 2 * W[q]).sum() / W[q].sum()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                tl += loss.item() / STEPS
            v = vloss(predict(net, D, kva, U, norm))
            hist.append((round(tl, 4), round(v / zero, 4)))
            if v < best:
                best, bad, state = v, 0, {k: x.clone() for k, x in net.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
        net.load_state_dict(state)
        pred = predict(net, D, kte, U, norm)
        info |= {"val_rel": round(best / zero, 5), "epochs": len(hist), "hist": hist}
    k = np.flatnonzero(te)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, k=k, pred=pred.astype(np.float32), mu=mu, sd=sd)
    info = {"task": task, "model": model, "year": year, "seed": seed, "n_train": int(tr.sum()), "n_test": len(k), "sec": round(time.time() - t0, 1)} | info
    with (out / "runs.jsonl").open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(info) + "\n")
    print({k: v for k, v in info.items() if k != "hist"}, flush=True)


# ---------------------------------------------------------------- scores
def gather(D, out, task, model, years, seeds):
    """(rows, seeds x rows x targets); predictions back in the units of the target, drift excluded."""
    K, R = [], []
    for y in years:
        q = [np.load(out / "preds" / f"{task.replace(':', '_')}__{model}__{y}__{s}.npz") for s in (seeds if model not in LINEAR else [0])]
        K.append(q[0]["k"])
        R.append(np.stack([a["pred"] * a["sd"] for a in q]))
    return np.concatenate(K), np.concatenate(R, 1)


def decile(D, k, v, h):
    o = L.outcomes(D.P, D.i[k], D.s[k], h)
    y = D.date[k].astype("datetime64[Y]").astype(int) + 1970
    big = np.zeros(len(k), bool)
    for q in np.unique(y):
        ok = (y == q) & np.isfinite(o["z"])
        big |= ok & (np.abs(v) >= np.quantile(np.abs(v[ok]), 0.9))
    up = v[big] > 0
    return float(np.mean(np.where(up, o["mid"][big], -o["mid"][big]))), float(np.mean(np.where(up, o["up"][big], o["dn"][big]))), int(big.sum())


def score_dir(D, out, models, years, seeds):
    led = out / "ledger.jsonl"
    first, last = f"{years[0]}-01-01", f"{years[-1]}-12-31"
    for m in models:
        if m in ("rev1h", "mom1d"):
            k = np.flatnonzero(np.isin(D.date.astype("datetime64[Y]").astype(int) + 1970, years))
            a = 18 + 6 if m == "rev1h" else 18 + 13  # last hour, last 24 hours
            v = np.repeat((D.X[k, a] * (-1 if m == "rev1h" else 1)).astype(float)[None, :, None], 3, 2)
        else:
            k, v = gather(D, out, "dir", m, years, seeds)
        for h, hold in enumerate(HOLD):
            if len(v) > 1:
                z = D.z[k, h]
                per = [round(L._ic(np.clip(x / np.sqrt(np.mean(x**2)), -4, 4), z), 4) for x in v[:, :, h].astype(float)]
            else:
                per = []
            x = v[:, :, h].mean(0).astype(float)
            r = L.score(D.P, D.i[k], D.s[k], x, hold, f"{m}", led, first, last)
            g, n, c = decile(D, k, x, hold)
            r |= {"seed_ic": per, "d10_gross": round(g, 2), "d10_net": round(n, 2), "d10_n": c}
            with (out / "direction.jsonl").open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(r) + "\n")
            print(r, flush=True)


def score_vol(D, out, models, years, seeds):
    ref = None
    for m in models:
        if "+" in m:
            q = [gather(D, out, "vol", a, years, seeds) for a in m.split("+")]
            k, p = q[0][0], np.mean([a[1].mean(0)[:, 0] for a in q], 0)
            per = []
        else:
            k, v = gather(D, out, "vol", m, years, seeds)
            p, per = v.mean(0)[:, 0], v[:, :, 0]
        y = np.concatenate([D.lv[np.load(out / "preds" / f"vol__har__{a}__0.npz")["k"]] - np.load(out / "preds" / f"vol__har__{a}__0.npz")["mu"][
            D.j[np.load(out / "preds" / f"vol__har__{a}__0.npz")["k"]], 0] for a in years])
        ok = np.isfinite(y)
        r2 = lambda x: round(float(1 - np.sum((y - x)[ok] ** 2) / np.sum(y[ok] ** 2)), 4)  # noqa: E731, B023
        yy, wk = D.date[k].astype("datetime64[Y]").astype(int) + 1970, D.P.week[D.i[k]]
        e = (y - p) ** 2
        r = {"task": "vol", "model": m, "r2": r2(p), "seed_r2": [r2(x) for x in per], "corr": round(float(np.corrcoef(p[ok], y[ok])[0, 1]), 4),
             "years": {int(a): round(float(1 - e[ok & (yy == a)].sum() / np.sum(y[ok & (yy == a)] ** 2)), 3) for a in years}}
        if ref is None:
            ref = e
        else:
            d = (ref - e)[ok]
            w = np.array([d[wk[ok] == a].mean() for a in np.unique(wk[ok])])
            r |= {"mse_gain_vs_first": round(float(d.mean() / ref[ok].mean()), 4), "t_weekly": round(float(w.mean() / (w.std() / np.sqrt(len(w)))), 2),
                  "weeks_better": round(float((w > 0).mean()), 2)}
        with (out / "ledger.jsonl").open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(r) + "\n")
        print(r, flush=True)


def score_plant(D, out, models, years, seeds, tasks):
    for t in tasks:
        what, a = t.split(":")
        S = D.plant(what)
        for m in models:
            try:
                k, v = gather(D, out, t, m, years, seeds)
            except FileNotFoundError:
                continue
            c = [round(float(np.corrcoef(x, S[k])[0, 1]), 3) for x in v[:, :, 0]]
            r = {"task": t, "model": m, "recovery_seeds": c, "recovery": round(float(np.mean(c)), 3), "recovery_avg_pred": round(float(np.corrcoef(v.mean(0)[:, 0], S[k])[0, 1]), 3)}
            with (out / "ledger.jsonl").open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(r) + "\n")
            print(r, flush=True)


def compare(D, out, models, years, seeds):
    """ic of each model minus ic of the first one, and of their equal-risk average; error from 2000 draws of whole weeks. Decile net bp with its weekly error."""
    rng = np.random.default_rng(0)
    unit = lambda x: np.clip(x / np.sqrt(np.mean(x**2)), -4, 4)  # noqa: E731
    for h, hold in enumerate(HOLD):
        ref = None
        for m in models:
            k, v = gather(D, out, "dir", m, years, seeds)
            z, wk = np.clip(D.z[k, h], -6, 6), D.P.week[D.i[k]]
            ok, x = np.isfinite(z), unit(v[:, :, h].mean(0).astype(float))
            ws, w = np.unique(wk[ok], return_inverse=True)
            draw = rng.multinomial(len(ws), np.full(len(ws), 1 / len(ws)), 2000)
            s_ = lambda a, b: draw @ np.bincount(w, a[ok] * b[ok])  # noqa: E731, B023
            ic = lambda a: s_(a, z) / np.sqrt(s_(a, a) * s_(z, z))  # noqa: E731, B023
            one = lambda a: float(a[ok] @ z[ok] / np.sqrt((a[ok] @ a[ok]) * (z[ok] @ z[ok])))  # noqa: E731, B023
            r = {"task": "compare", "model": m, "h": hold, "ic": round(one(x), 4), "ic_se": round(float(ic(x).std()), 4)}
            o = L.outcomes(D.P, D.i[k], D.s[k], hold)
            net, y = np.where(x > 0, o["up"], o["dn"]), D.date[k].astype("datetime64[Y]").astype(int)
            big = np.zeros(len(k), bool)
            for q in np.unique(y):
                g = (y == q) & np.isfinite(o["z"])
                big |= g & (np.abs(x) >= np.quantile(np.abs(x[g]), 0.9))
            a, b = np.bincount(w, np.where(big, net, 0)[ok]), np.bincount(w, big[ok])
            r |= {"d10_net": round(float(a.sum() / b.sum()), 2), "d10_net_se": round(float(((draw @ a) / (draw @ b)).std()), 2),
                  "d10_years": {int(q) + 1970: round(float(net[big & (y == q)].mean()), 2) for q in np.unique(y)}}
            if ref is None:
                ref = x
            else:
                avg = unit(x + ref)
                r |= {"diff": round(one(x) - one(ref), 4), "diff_se": round(float((ic(x) - ic(ref)).std()), 4), "avg_ic": round(one(avg), 4),
                      "avg_minus_first": round(one(avg) - one(ref), 4), "avg_diff_se": round(float((ic(avg) - ic(ref)).std()), 4), "corr_with_first": round(float(np.corrcoef(x, ref)[0, 1]), 2)}
            with (out / "ledger.jsonl").open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(r) + "\n")
            print(r, flush=True)


def causal(P):
    full = Data(P)
    norm = np.stack([np.zeros(len(CH)), np.ones(len(CH))]).astype(np.float32)
    for c in (0.45, 0.7, 0.9):
        n = int(len(P.t) * c) // 6 * 6
        part = Data(P.upto(n))
        k = np.flatnonzero(full.i < n)
        assert np.array_equal(full.i[k], part.i) and np.array_equal(full.j[k], part.j)
        assert np.allclose(full.X[k], part.X, atol=1e-4), np.abs(full.X[k] - part.X).max(0)
        q = np.arange(len(k) - 500, len(k))
        assert torch.allclose(full.seq(q, norm), part.seq(q, norm), atol=1e-4)
        print("causal at", n, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("panel")
    ap.add_argument("do", choices=["run", "score", "vol", "plant", "compare", "causal"])
    ap.add_argument("--task", default="dir")
    ap.add_argument("--models", default="ridge")
    ap.add_argument("--years", default="2014,2015,2016")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", default=str(Path(__file__).parent))
    a = ap.parse_args()
    P, out = L.load(a.panel), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    models, years, seeds = a.models.split(","), [int(x) for x in a.years.split(",")], [int(x) for x in a.seeds.split(",")]
    if a.do == "causal":
        causal(P)
        sys.exit()
    D = Data(P)
    D.targets()
    print(len(D.i), "decisions", D.X.shape, flush=True)
    if a.do == "run":
        jobs = [(t, m, y, s) for t in a.task.split(",") for s in seeds for m in models for y in years if s == seeds[0] or m not in LINEAR]
        with ThreadPoolExecutor(2) as ex:  # two fits side by side, one thread each
            for q in [ex.submit(run, D, t, m, y, s if m not in LINEAR else 0, out) for t, m, y, s in jobs]:
                q.result()
    elif a.do == "score":
        score_dir(D, out, models, years, seeds)
    elif a.do == "vol":
        score_vol(D, out, models, years, seeds)
    elif a.do == "compare":
        compare(D, out, models, years, seeds)
    else:
        score_plant(D, out, models, years, seeds, a.task.split(","))
