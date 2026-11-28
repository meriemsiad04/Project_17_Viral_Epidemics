"""LSTM forecaster of the hospitalisation curve (patients in hospital / million).

Input  : the last 28 days of [log hospital load, log cases, 7-day growth of both]
Output : the next 14 days of hospital load (predicted as log-change vs. today,
         which makes one global model usable across countries of any size).

A single model is trained on all countries (time split: train < 2022-04,
test >= 2022-05) and compared with two baselines: persistence and a linear
trend extrapolation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .config import LSTM_DIR, LSTM_HORIZON, LSTM_INPUT_DAYS, LSTM_TEST_START, LSTM_TRAIN_END, SEED

FEATURES = ["log_hosp", "log_cases", "d7_hosp", "d7_cases"]


def make_features(g: pd.DataFrame) -> pd.DataFrame:
    """g: one country, daily index, with columns hosp_pm & cases_pm."""
    f = pd.DataFrame(index=g.index)
    f["log_hosp"] = np.log1p(g["hosp_pm"].clip(lower=0))
    f["log_cases"] = np.log1p(g["cases_pm"].clip(lower=0))
    f["d7_hosp"] = f["log_hosp"].diff(7)
    f["d7_cases"] = f["log_cases"].diff(7)
    return f


class HospLSTM(nn.Module):
    def __init__(self, n_features: int = len(FEATURES), hidden: int = 64, horizon: int = LSTM_HORIZON):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Sequential(nn.Linear(hidden, 64), nn.ReLU(), nn.Linear(64, horizon))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


def _windows(panel: pd.DataFrame):
    """Yield (location, input_start_date, X[28,F], y[14] (log-change), last_log_hosp)."""
    L, H = LSTM_INPUT_DAYS, LSTM_HORIZON
    for loc, g in panel.groupby("location"):
        g = g.set_index("date").sort_index()
        f = make_features(g)
        arr = f[FEATURES].to_numpy(np.float32)
        lh = f["log_hosp"].to_numpy(np.float32)
        dates = f.index
        for s in range(0, len(f) - L - H + 1):
            x = arr[s : s + L]
            y = lh[s + L : s + L + H]
            if np.isnan(x).any() or np.isnan(y).any():
                continue
            yield loc, dates[s], dates[s + L + H - 1], x, y - lh[s + L - 1], lh[s + L - 1]


def _stats(X):
    flat = X.reshape(-1, X.shape[-1])
    return flat.mean(0), flat.std(0) + 1e-6


def train(panel: pd.DataFrame, out_dir: Path = LSTM_DIR, epochs: int = 25, log=print) -> dict:
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = list(_windows(panel))
    locs = np.array([r[0] for r in rows])
    starts = pd.DatetimeIndex([r[1] for r in rows])
    ends = pd.DatetimeIndex([r[2] for r in rows])
    X = np.stack([r[3] for r in rows])
    Y = np.stack([r[4] for r in rows]).astype(np.float32)
    last = np.array([r[5] for r in rows], dtype=np.float32)

    tr = np.where(ends < LSTM_TRAIN_END)[0]
    te = np.where(starts >= LSTM_TEST_START)[0]
    # validation = last 10% of training windows (chronologically)
    tr = tr[np.argsort(ends[tr])]
    n_va = int(0.1 * len(tr))
    va, tr = tr[-n_va:], tr[:-n_va]
    log(f"LSTM windows: train={len(tr)} val={len(va)} test={len(te)} countries={len(set(locs))}")

    mu, sd = _stats(X[tr])
    Xn = ((X - mu) / sd).astype(np.float32)

    model = HospLSTM()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    loss_fn = nn.HuberLoss(delta=0.1)
    bs, best, best_state, history = 256, 1e9, None, []
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(tr)
        tot = 0.0
        for b in range(0, len(perm), bs):
            bi = perm[b : b + bs]
            pred = model(torch.from_numpy(Xn[bi]))
            loss = loss_fn(pred, torch.from_numpy(Y[bi]))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(bi)
        model.eval()
        with torch.no_grad():
            v = loss_fn(model(torch.from_numpy(Xn[va])), torch.from_numpy(Y[va])).item()
        history.append({"epoch": ep + 1, "train_loss": tot / len(tr), "val_loss": v})
        if v < best:
            best, best_state = v, {k: t.clone() for k, t in model.state_dict().items()}
        if (ep + 1) % 5 == 0:
            log(f"epoch {ep + 1}/{epochs}  train={tot / len(tr):.5f}  val={v:.5f}")
    model.load_state_dict(best_state)

    metrics = _evaluate(model, Xn[te], X[te], Y[te], last[te])
    metrics.update({"n_train": int(len(tr)), "n_val": int(len(va)), "countries": sorted(set(locs.tolist())),
                    "history": history})
    torch.save(model.state_dict(), out_dir / "model.pt")
    (out_dir / "scaler.json").write_text(json.dumps({"mu": mu.tolist(), "sd": sd.tolist()}))
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def reevaluate(panel: pd.DataFrame, model_dir: Path = LSTM_DIR) -> dict:
    """Recompute test metrics for the saved model (no retraining)."""
    rows = [r for r in _windows(panel) if r[1] >= pd.Timestamp(LSTM_TEST_START)]
    X = np.stack([r[3] for r in rows])
    Y = np.stack([r[4] for r in rows]).astype(np.float32)
    last = np.array([r[5] for r in rows], dtype=np.float32)
    fc = HospForecaster(model_dir)
    Xn = ((X - fc.mu) / fc.sd).astype(np.float32)
    old = json.loads((model_dir / "metrics.json").read_text())
    old.update(_evaluate(fc.model, Xn, X, Y, last))
    (model_dir / "metrics.json").write_text(json.dumps(old, indent=2))
    return old


# Upper bound used to keep the naive trend baseline physically plausible
# (the highest hospital load ever observed in the panel is ~1,500 / million).
_MAX_HOSP_PM = 2000.0


def _evaluate(model, Xn, X, Y, last) -> dict:
    """Test metrics in patients / million for the LSTM and two baselines."""
    model.eval()
    with torch.no_grad():
        p = model(torch.from_numpy(Xn)).numpy()
    true = np.expm1(Y + last[:, None])
    lstm = np.expm1(p + last[:, None])
    persist = np.repeat(np.expm1(last[:, None]), LSTM_HORIZON, axis=1)
    slope = X[:, -1, FEATURES.index("d7_hosp")] / 7.0          # log-change per day
    trend = np.clip(np.expm1(last[:, None] + slope[:, None] * np.arange(1, LSTM_HORIZON + 1)[None]),
                    0, _MAX_HOSP_PM)

    def _m(pred):
        err = np.abs(pred - true)
        mape = err / np.maximum(true, 1.0)
        return {"mae": float(err.mean()), "mae_h7": float(err[:, 6].mean()), "mae_h14": float(err[:, 13].mean()),
                "mape": float(np.median(mape)), "mape_h14": float(np.median(mape[:, 13]))}

    # trend direction accuracy at h=14 (up / down by more than 10%)
    def _dir(a):
        r = a[:, 13] / np.maximum(np.expm1(last), 1.0)
        return np.where(r > 1.1, 1, np.where(r < 0.9, -1, 0))

    return {
        "n_test": int(len(Y)),
        "lstm": _m(lstm), "persistence": _m(persist), "linear_trend": _m(trend),
        "direction_accuracy_h14": {"lstm": float((_dir(lstm) == _dir(true)).mean()),
                                   "linear_trend": float((_dir(trend) == _dir(true)).mean())},
    }


class HospForecaster:
    def __init__(self, model_dir: Path = LSTM_DIR):
        s = json.loads((model_dir / "scaler.json").read_text())
        self.mu, self.sd = np.array(s["mu"], np.float32), np.array(s["sd"], np.float32)
        self.model = HospLSTM()
        self.model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu"))
        self.model.eval()

    @torch.no_grad()
    def forecast(self, country_df: pd.DataFrame, as_of) -> pd.DataFrame | None:
        """Forecast the 14 days after ``as_of`` using the 28 days ending at ``as_of``."""
        g = country_df.set_index("date").sort_index().loc[:as_of]
        f = make_features(g)[FEATURES].tail(LSTM_INPUT_DAYS)
        if len(f) < LSTM_INPUT_DAYS or f.isna().any().any():
            return None
        x = ((f.to_numpy(np.float32) - self.mu) / self.sd)[None]
        d = self.model(torch.from_numpy(x)).numpy()[0]
        last = f["log_hosp"].iloc[-1]
        idx = pd.date_range(f.index[-1] + pd.Timedelta(days=1), periods=LSTM_HORIZON, freq="D")
        return pd.DataFrame({"date": idx, "forecast_hosp_pm": np.expm1(last + d)})
