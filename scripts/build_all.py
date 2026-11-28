"""Build every artifact used by the Streamlit app.

    python scripts/build_all.py            # all stages
    python scripts/build_all.py --only lstm tree

Stages: transformer -> web (daily signal + early warning) -> panel -> lstm -> tree
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from epidemic import epi_data, hospital_lstm, lexicon, recommender, text_transformer, web_signals  # noqa: E402
from epidemic.config import (ART_DIR, EARLY_WARNING, JHU_DAILY, TRANSFORMER_DIR, TWEET_SAMPLES,  # noqa: E402
                             WEB_DAILY)


def stage_transformer():
    df = web_signals.load_tweets()
    print(f"{len(df)} unique dated tweets")
    m = text_transformer.train(df["Text"].tolist())
    print(json.dumps({k: m[k] for k in ["macro_f1", "context_only_any_recall", "false_positive_rate_on_negatives"]}))


def stage_web():
    df = web_signals.load_tweets()
    ext = text_transformer.SymptomExtractor(TRANSFORMER_DIR)
    t0 = time.time()
    probs = ext.predict(df["Text"].tolist())
    print(f"Transformer inference on {len(df)} tweets: {time.time() - t0:.0f}s")

    daily = web_signals.daily_signal(df, probs)
    alerts = web_signals.detect_alerts(daily["clinical_rate"])
    daily["alert"] = alerts["alert"].fillna(False)
    daily["zscore"] = alerts["zscore"]
    # also keep the lexicon-only counts for comparison
    lex = np.array([lexicon.weak_labels(text_transformer.clean_text(t)) for t in df["Text"]])
    daily["lexicon_clinical"] = pd.Series(lex[:, :4].max(1), index=df.index).groupby(df["date"].values).sum()
    daily.to_csv(WEB_DAILY)

    # sample tweets for the explorer page: most confident per class + random
    rows = []
    for i, c in enumerate(lexicon.SYMPTOM_CLASSES):
        top = np.argsort(-probs[:, i])[:150]
        rows.append(df.iloc[top].assign(top_class=c))
    rnd = df.sample(1500, random_state=0).assign(top_class="random")
    samp = pd.concat(rows + [rnd])
    pidx = samp.index.to_numpy()
    for i, c in enumerate(lexicon.SYMPTOM_CLASSES):
        samp[f"p_{c}"] = probs[pidx, i]
    samp[["date", "Language", "Text", "top_class"] + [f"p_{c}" for c in lexicon.SYMPTOM_CLASSES]].to_csv(
        TWEET_SAMPLES, index=False)

    jhu = web_signals.load_jhu_daily()
    jhu.to_csv(JHU_DAILY)
    ew = {}
    for target in ["new_world", "new_china", "new_outside_china"]:
        ll = web_signals.lead_lag(daily["clinical_rate"], jhu[target])
        best = ll.loc[ll["corr"].idxmax()]
        ew[target] = {"table": ll.to_dict("records"), "best_lag": int(best["lag_days"]), "best_corr": float(best["corr"])}
        print(f"lead/lag vs {target}: best lag {int(best['lag_days'])} d (r={best['corr']:.2f})")
    ew["alert_dates"] = [d.strftime("%Y-%m-%d") for d in daily.index[daily["alert"].astype(bool)]]
    EARLY_WARNING.write_text(json.dumps(ew, indent=2))


def stage_panel():
    p = epi_data.build_panel()
    print(f"panel: {len(p)} rows, {p['location'].nunique()} countries, {p['date'].min().date()} -> {p['date'].max().date()}")


def stage_lstm():
    m = hospital_lstm.train(epi_data.load_panel())
    print(json.dumps({k: m[k] for k in ["lstm", "persistence", "linear_trend", "direction_accuracy_h14"]}, indent=1))


def stage_tree():
    recommender.train(epi_data.load_panel())


STAGES = {"transformer": stage_transformer, "web": stage_web, "panel": stage_panel, "lstm": stage_lstm, "tree": stage_tree}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=list(STAGES))
    args = ap.parse_args()
    ART_DIR.mkdir(exist_ok=True)
    for name in args.only or STAGES:
        print(f"\n=== {name} ===")
        t0 = time.time()
        STAGES[name]()
        print(f"[{name}] done in {time.time() - t0:.0f}s")
