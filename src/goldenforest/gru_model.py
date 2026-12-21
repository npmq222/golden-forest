"""
Canopy-style PyTorch sequence GRU (`CanopyGRU`) combining a causal sequence of daily channels
with tabular cross-sectional / regime features (inspired by Canopy's `GruPnl`, zero leakage).

Design:
- RankGauss (`QuantileTransformer(output_distribution="normal")`) fitted strictly on train rows
  for both sequence channels and tabular features.
- Appends a binary `missing_mask` channel to every timestep `(B, L, C + 1)`.
- Architecture:
    nn.GRU(C + 1, hidden=32, num_layers=1, batch_first=True)
    -> nn.Dropout(0.25)
    -> concat last hidden state with tabular `vec` (32 + F)
    -> nn.Linear(32 + F, 1)
- Loss: weighted Huber (`SmoothL1Loss(beta=1.5)`), `AdamW(lr=1e-3, weight_decay=2e-3)`,
  gradient clipping `1.0`, `max_epochs=30`, internal purged temporal validation split
  (last 15% of train fold with `exit_ms < val_start_ms`) for early stopping (`patience=6`).
"""

from __future__ import annotations

import copy
import math
import random

import numpy as np
from sklearn.preprocessing import QuantileTransformer


def _seed_all(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _impute_and_rankgauss_seq(
    X_seq_tr: np.ndarray,
    X_seq_ev: np.ndarray,
    mask_tr: np.ndarray,
    mask_ev: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit RankGauss strictly on valid (non-missing) train sequence timesteps and transform."""
    n_tr, seq_len, n_ch = X_seq_tr.shape
    n_ev = X_seq_ev.shape[0]
    valid_tr = (~mask_tr.squeeze(-1).astype(bool)).reshape(-1)
    flat_tr = X_seq_tr.reshape(-1, n_ch)
    flat_ev = X_seq_ev.reshape(-1, n_ch)

    if valid_tr.sum() < 10:
        out_tr = np.zeros_like(X_seq_tr, dtype=np.float32)
        out_ev = np.zeros_like(X_seq_ev, dtype=np.float32)
        return np.concatenate([out_tr, mask_tr.astype(np.float32)], axis=-1), np.concatenate([out_ev, mask_ev.astype(np.float32)], axis=-1)

    fit_mat = flat_tr[valid_tr].astype(np.float64)
    med = np.nanmedian(fit_mat, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    fit_imp = np.where(np.isfinite(fit_mat), fit_mat, med)
    n_q = min(300, max(10, fit_imp.shape[0]))
    qt = QuantileTransformer(n_quantiles=n_q, output_distribution="normal", random_state=seed)
    qt.fit(fit_imp)

    def _xf(flat: np.ndarray, m_arr: np.ndarray, n_rows: int) -> np.ndarray:
        imp = np.where(np.isfinite(flat), flat, med).astype(np.float64)
        z = np.clip(qt.transform(imp), -5.0, 5.0).astype(np.float32)
        z = z.reshape(n_rows, seq_len, n_ch)
        miss = m_arr.astype(np.float32)
        z = np.where(miss > 0.5, 0.0, z)
        return np.concatenate([z, miss], axis=-1)

    return _xf(flat_tr, mask_tr, n_tr), _xf(flat_ev, mask_ev, n_ev)


def _impute_and_rankgauss_tab(X_tr: np.ndarray, X_ev: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xt = np.where(np.isfinite(X_tr), X_tr, med).astype(np.float64)
    Xe = np.where(np.isfinite(X_ev), X_ev, med).astype(np.float64)
    n_q = min(300, max(10, Xt.shape[0]))
    qt = QuantileTransformer(n_quantiles=n_q, output_distribution="normal", random_state=seed)
    Xtz = np.clip(qt.fit_transform(Xt), -5.0, 5.0).astype(np.float32)
    Xez = np.clip(qt.transform(Xe), -5.0, 5.0).astype(np.float32)
    return Xtz, Xez


class CanopyGRU:
    def __init__(
        self,
        *,
        hidden: int = 32,
        num_layers: int = 1,
        dropout: float = 0.25,
        lr: float = 1e-3,
        weight_decay: float = 2e-3,
        beta: float = 1.5,
        batch_size: int = 64,
        max_epochs: int = 30,
        patience: int = 6,
        seed: int = 0,
    ) -> None:
        self.hidden = hidden
        self.num_layers = num_layers
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.beta = beta
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.seed = seed
        self.best_epoch_: int = 0
        self.val_loss_: float = math.nan

    def fit_predict(
        self,
        X_seq_tr: np.ndarray,
        mask_tr: np.ndarray,
        X_tab_tr: np.ndarray,
        y_tr: np.ndarray,
        w_tr: np.ndarray,
        dec_ms_tr: np.ndarray,
        exit_ms_tr: np.ndarray,
        X_seq_ev: np.ndarray,
        mask_ev: np.ndarray,
        X_tab_ev: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fit strictly on train slice with internal purged temporal val split; return (pred_tr, pred_ev)."""
        import torch
        import torch.nn as nn

        _seed_all(self.seed)
        seq_tr, seq_ev = _impute_and_rankgauss_seq(X_seq_tr, X_seq_ev, mask_tr, mask_ev, self.seed)
        tab_tr, tab_ev = _impute_and_rankgauss_tab(X_tab_tr, X_tab_ev, self.seed)

        n_tr = len(y_tr)
        d_seq = seq_tr.shape[2]
        d_tab = tab_tr.shape[1]

        # Internal purged temporal validation split (last 15% of train fold)
        order = np.argsort(dec_ms_tr, kind="stable")
        n_cut = max(int(n_tr * 0.85), 1)
        if n_tr >= 60 and n_cut < n_tr:
            val_idx = order[n_cut:]
            val_start_ms = int(dec_ms_tr[val_idx[0]])
            inner_tr_idx = order[:n_cut]
            inner_tr_idx = inner_tr_idx[exit_ms_tr[inner_tr_idx] < val_start_ms]
            if len(inner_tr_idx) < 30:
                inner_tr_idx = order[:n_cut]
        else:
            inner_tr_idx = np.arange(n_tr)
            val_idx = np.array([], dtype=np.int64)

        w_norm = np.asarray(w_tr, dtype=np.float32)
        wm = float(np.mean(w_norm))
        if wm > 0:
            w_norm = w_norm / wm

        class _Net(nn.Module):
            def __init__(self, d_s: int, d_t: int, h: int, nl: int, dr: float):
                super().__init__()
                self.gru = nn.GRU(d_s, h, nl, batch_first=True, dropout=dr if nl > 1 else 0.0)
                self.drop = nn.Dropout(dr)
                self.head = nn.Linear(h + d_t, 1)

            def forward(self, s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                _, h_n = self.gru(s)
                z = torch.cat([self.drop(h_n[-1]), t], dim=1)
                return self.head(z).squeeze(1)

        net = _Net(d_seq, d_tab, self.hidden, self.num_layers, self.dropout)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.SmoothL1Loss(reduction="none", beta=self.beta)

        t_seq_tr = torch.as_tensor(seq_tr, dtype=torch.float32)
        t_tab_tr = torch.as_tensor(tab_tr, dtype=torch.float32)
        t_y_tr = torch.as_tensor(y_tr, dtype=torch.float32)
        t_w_tr = torch.as_tensor(w_norm, dtype=torch.float32)
        t_seq_ev = torch.as_tensor(seq_ev, dtype=torch.float32)
        t_tab_ev = torch.as_tensor(tab_ev, dtype=torch.float32)

        rng = np.random.default_rng(self.seed)
        best_val = math.inf
        best_state = copy.deepcopy(net.state_dict())
        best_ep = 0
        no_imp = 0

        for ep in range(1, self.max_epochs + 1):
            net.train()
            perm = rng.permutation(inner_tr_idx)
            for s0 in range(0, len(perm), self.batch_size):
                bi = perm[s0 : s0 + self.batch_size]
                if len(bi) == 0:
                    continue
                idx_t = torch.as_tensor(bi, dtype=torch.long)
                opt.zero_grad()
                pred = net(t_seq_tr[idx_t], t_tab_tr[idx_t])
                loss = (loss_fn(pred, t_y_tr[idx_t]) * t_w_tr[idx_t]).mean()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()

            if len(val_idx) > 0:
                net.eval()
                with torch.no_grad():
                    vi = torch.as_tensor(val_idx, dtype=torch.long)
                    vp = net(t_seq_tr[vi], t_tab_tr[vi])
                    vl = float((loss_fn(vp, t_y_tr[vi]) * t_w_tr[vi]).mean().item())
                if vl < best_val - 1e-6:
                    best_val = vl
                    best_state = copy.deepcopy(net.state_dict())
                    best_ep = ep
                    no_imp = 0
                else:
                    no_imp += 1
                    if no_imp >= self.patience:
                        break
            else:
                best_state = copy.deepcopy(net.state_dict())
                best_ep = ep

        net.load_state_dict(best_state)
        self.best_epoch_ = best_ep
        self.val_loss_ = best_val

        net.eval()
        with torch.no_grad():
            p_tr = net(t_seq_tr, t_tab_tr).numpy().astype(np.float64)
            p_ev = net(t_seq_ev, t_tab_ev).numpy().astype(np.float64)
        return p_tr, p_ev
