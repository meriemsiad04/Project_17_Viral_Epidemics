"""Turn tweets into a daily *weak web signal* and compare it with official cases.

- ``load_tweets``        : read + clean the Kaggle tweets dataset
- ``daily_signal``       : per-day volume and share of tweets per symptom class
- ``load_jhu_daily``     : JHU daily new confirmed cases (World / China / outside China)
- ``lead_lag``           : cross-correlation of growth rates at several lags
- ``detect_alerts``      : rolling z-score anomaly detection on the web signal
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import lexicon
from .config import JHU_CSV, TWEETS_CSV


def load_tweets(path=TWEETS_CSV) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=["Datetime", "Text", "Language", "LikeCount", "RetweetCount"], low_memory=False)
    df["date"] = pd.to_datetime(df["Datetime"], errors="coerce", utc=True).dt.tz_localize(None).dt.normalize()
    df = df.dropna(subset=["date", "Text"]).drop_duplicates(subset=["Text"])
    df["Language"] = df["Language"].fillna("und")
    return df.reset_index(drop=True)


MIN_DAILY_TWEETS = 50  # below this, the daily share is too noisy to use


def daily_signal(df: pd.DataFrame, probs: np.ndarray, threshold: float = 0.5) -> pd.DataFrame:
    """Aggregate Transformer predictions per day."""
    classes = lexicon.SYMPTOM_CLASSES
    flags = pd.DataFrame(probs >= threshold, columns=classes, index=df.index).astype(int)
    flags["any_symptom"] = flags[classes].max(axis=1)
    # "clinical" = an actual symptom, not just generic case talk
    flags["clinical"] = flags[["fever", "respiratory", "pneumonia", "general"]].max(axis=1)
    flags["date"] = df["date"].values
    g = flags.groupby("date")
    out = g.sum()
    out.insert(0, "tweets", g.size())
    out = out.asfreq("D").fillna(0)
    enough = out["tweets"] >= MIN_DAILY_TWEETS
    for c in classes + ["any_symptom", "clinical"]:
        out[f"{c}_rate"] = (out[c] / out["tweets"]).where(enough)
    out.index.name = "date"
    return out


def load_jhu_daily(path=JHU_CSV, end="2020-03-31") -> pd.DataFrame:
    raw = pd.read_csv(path)
    dates = raw.columns[4:]
    china = raw[raw["Country/Region"] == "China"][dates].sum()
    world = raw[dates].sum()
    cum = pd.DataFrame({"world": world, "china": china})
    cum["outside_china"] = cum["world"] - cum["china"]
    cum.index = pd.to_datetime(cum.index, format="%m/%d/%y")
    new = cum.diff().clip(lower=0).fillna(cum.iloc[0]).astype(float)
    new.columns = [f"new_{c}" for c in new.columns]
    out = pd.concat([cum.add_prefix("cum_"), new], axis=1)
    out.index.name = "date"
    return out.loc[:end]


def _growth(s: pd.Series, smooth: int = 3) -> pd.Series:
    return np.log1p(s.rolling(smooth, min_periods=1).mean()).diff()


def lead_lag(rate: pd.Series, cases: pd.Series, max_lag: int = 10) -> pd.DataFrame:
    """Correlation between the symptom-tweet *share* at t and case growth at t+lag.

    We use the share (not raw counts) because the scraped tweet volume varies
    from 0 to 45k tweets/day for reasons unrelated to the epidemic.
    A positive best lag means the web signal *leads* official cases.
    """
    s, c = rate.rolling(3, min_periods=2).mean(), _growth(cases)
    rows = []
    for lag in range(-max_lag, max_lag + 1):
        pair = pd.concat([s, c.shift(-lag)], axis=1).dropna()
        if len(pair) >= 10:
            rows.append({"lag_days": lag, "corr": float(pair.corr().iloc[0, 1]), "n": len(pair)})
    return pd.DataFrame(rows)


def detect_alerts(series: pd.Series, window: int = 7, z: float = 2.0) -> pd.DataFrame:
    """Flag days where the signal exceeds its trailing mean by ``z`` std devs."""
    s = series.astype(float)
    mu = s.shift(1).rolling(window, min_periods=4).mean()
    sd = s.shift(1).rolling(window, min_periods=4).std().replace(0, np.nan)
    zs = (s - mu) / sd
    return pd.DataFrame({"value": s, "baseline": mu, "zscore": zs, "alert": zs >= z})
