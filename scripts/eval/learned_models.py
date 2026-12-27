"""Tiny per-frame fall scorers in torch: logistic regression, a small MLP, a small GRU.

Hyperparameters are fixed here and never tuned on any fold. Training samples are the labeled
frames (y = 0 or 1, see learned_data.frame_labels) taken at about 15 Hz so 30 fps footage does
not count double. Classes are balanced by weight. All models output P(fall) per frame.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

import learned_data as D



CFG = {
    "lr": dict(kind="window", hidden=0, wd=1e-3, steps=200),
    "mlp": dict(kind="window", hidden=16, wd=1e-3, steps=600),
    "gru": dict(kind="seq", hidden=16, wd=1e-4, epochs=15, batch=512, neg_hz=5.0),
}
MODELS = list(CFG)


class Window(nn.Module):
    def __init__(self, n_in: int, hidden: int):
        super().__init__()
        if hidden:
            self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden),
                                     nn.ReLU(), nn.Linear(hidden, 1))
        else:
            self.net = nn.Linear(n_in, 1)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class Seq(nn.Module):
    def __init__(self, n_in: int, hidden: int):
        super().__init__()
        self.gru = nn.GRU(n_in, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        _, h = self.gru(x)
        return self.head(h[-1]).squeeze(-1)


def _rows(recs: list[dict], neg_hz: float = 15.0):
    """(record index, frame index, y) of training frames, ~15 Hz positives, neg_hz negatives."""
    out = []
    for i, r in enumerate(recs):
        y = r["y"]
        sp = max(1, int(round(r["fps"] / 15.0)))
        sn = max(1, int(round(r["fps"] / neg_hz)))
        k = np.arange(len(y))
        pos = k[(y == 1) & (k % sp == 0)]
        neg = k[(y == 0) & (k % sn == 0)]
        out.append(np.stack([np.full(len(pos), i), pos, np.ones(len(pos), int)], 1))
        out.append(np.stack([np.full(len(neg), i), neg, np.zeros(len(neg), int)], 1))
    return np.concatenate(out)


def _seq(r: dict, frames: np.ndarray) -> np.ndarray:
    idx = D.seq_index(r["t"])[frames]  # [n, L]
    x = r["S"][idx]  # [n, L, F]
    # steps before the segment's first frame read frame 0: mark them absent
    early = (r["t"][frames][:, None] - (np.arange(D.SEQ_LEN)[::-1] / D.SEQ_HZ)[None, :]) < 0
    x = x.copy()
    x[early] = 0.0
    return x


def fit(name: str, recs: list[dict], seed: int = 0) -> dict:
    cfg = CFG[name]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if cfg["kind"] == "window":
        rows = _rows(recs)
        X = np.stack([recs[i]["X"][k] for i, k, _ in rows])
        y = rows[:, 2].astype(np.float32)
        mu, sd = X.mean(0), X.std(0) + 1e-6
        Xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
        yt = torch.tensor(y)
        pw = torch.tensor((y == 0).sum() / max((y == 1).sum(), 1), dtype=torch.float32)
        model = Window(X.shape[1], cfg["hidden"])
        lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
        if cfg["hidden"] == 0:
            opt = torch.optim.LBFGS(model.parameters(), lr=0.5, max_iter=cfg["steps"],
                                    line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                loss = lossf(model(Xt), yt) + cfg["wd"] * (model.net.weight ** 2).sum()
                loss.backward()
                return loss
            opt.step(closure)
        else:
            opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=cfg["wd"])
            for _ in range(cfg["steps"]):
                opt.zero_grad()
                loss = lossf(model(Xt), yt)
                loss.backward()
                opt.step()
        return dict(name=name, model=model, mu=mu, sd=sd)
    # sequence model
    rows = _rows(recs, neg_hz=cfg["neg_hz"])
    X = np.concatenate([_seq(recs[i], rows[rows[:, 0] == i, 1])
                        for i in np.unique(rows[:, 0])])
    order = np.concatenate([np.nonzero(rows[:, 0] == i)[0] for i in np.unique(rows[:, 0])])
    y = rows[order, 2].astype(np.float32)
    flat = X.reshape(-1, X.shape[-1])
    mu, sd = flat.mean(0), flat.std(0) + 1e-6
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(y)
    pw = torch.tensor((y == 0).sum() / max((y == 1).sum(), 1), dtype=torch.float32)
    model = Seq(X.shape[-1], cfg["hidden"])
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=cfg["wd"])
    n = len(y)
    for _ in range(cfg["epochs"]):
        perm = rng.permutation(n)
        for b in range(0, n, cfg["batch"]):
            j = perm[b:b + cfg["batch"]]
            opt.zero_grad()
            loss = lossf(model(Xt[j]), yt[j])
            loss.backward()
            opt.step()
    return dict(name=name, model=model, mu=mu, sd=sd)


@torch.no_grad()
def predict(m: dict, r: dict) -> np.ndarray:
    model = m["model"].eval()
    if CFG[m["name"]]["kind"] == "window":
        x = torch.tensor((r["X"] - m["mu"]) / m["sd"], dtype=torch.float32)
        return torch.sigmoid(model(x).double()).numpy()  # float64: no saturation below logit ~36
    out = []
    n = len(r["t"])
    for b in range(0, n, 8192):
        fr = np.arange(b, min(n, b + 8192))
        x = torch.tensor((_seq(r, fr) - m["mu"]) / m["sd"], dtype=torch.float32)
        out.append(torch.sigmoid(model(x).double()).numpy())
    return np.concatenate(out)


def save(m: dict, path: Path, extra: dict) -> None:
    torch.save(dict(name=m["name"], state=m["model"].state_dict(), mu=m["mu"], sd=m["sd"],
                    extra=extra), path)


def load(path: Path) -> tuple[dict, dict]:
    d = torch.load(path, weights_only=False)
    cfg = CFG[d["name"]]
    n_in = len(d["mu"])
    model = Window(n_in, cfg["hidden"]) if cfg["kind"] == "window" else Seq(n_in, cfg["hidden"])
    model.load_state_dict(d["state"])
    return dict(name=d["name"], model=model, mu=d["mu"], sd=d["sd"]), d["extra"]
