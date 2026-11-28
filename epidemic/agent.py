"""Epidemic-response agent: chains the three models into one decision.

Steps
1. Observe   – read the epidemic state of a country at a given date.
2. Listen    – Transformer on tweets (pasted by the user, or the archived
               Jan–Feb 2020 web signal) -> web alert yes/no.
3. Forecast  – LSTM: hospital load over the next 14 days.
4. Assess    – Decision tree: risk level in 14 days + its decision path.
5. Decide    – Escalate the level by one if the web signal or the LSTM
               forecast shows a rising wave, then list barrier measures.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import lexicon
from .config import RISK_LABELS, risk_level
from .recommender import add_features


@dataclass
class AgentReport:
    country: str
    date: pd.Timestamp
    state: dict
    steps: list[dict] = field(default_factory=list)
    forecast: pd.DataFrame | None = None
    tree_level: int = 0
    tree_proba: np.ndarray | None = None
    final_level: int = 0
    measures: list[str] = field(default_factory=list)
    web: dict | None = None


class EpidemicAgent:
    def __init__(self, panel: pd.DataFrame, forecaster, recommender, extractor=None, web_daily=None):
        self.panel = add_features(panel)
        self.forecaster = forecaster
        self.recommender = recommender
        self.extractor = extractor
        self.web_daily = web_daily

    # -- step 2 -------------------------------------------------------------
    def listen(self, tweets: list[str] | None, date: pd.Timestamp) -> dict:
        if tweets and self.extractor is not None:
            probs = self.extractor.predict(tweets)
            flags = probs >= 0.5
            clinical = flags[:, :4].any(1)
            rate = float(clinical.mean())
            per_class = {c: int(flags[:, i].sum()) for i, c in enumerate(lexicon.SYMPTOM_CLASSES)}
            # Alert if the share of clinical symptom tweets is well above the
            # baseline observed in the Jan–Feb 2020 corpus.
            base = float(self.web_daily["clinical_rate"].median()) if self.web_daily is not None else 0.03
            alert = rate >= max(3 * base, 0.10) and flags.shape[0] >= 5
            return {"source": f"{len(tweets)} tweets analysés par le Transformer", "clinical_rate": rate,
                    "baseline_rate": base, "per_class": per_class, "alert": bool(alert), "probs": probs}
        if (self.web_daily is not None and date in self.web_daily.index
                and pd.notna(self.web_daily.loc[date, "clinical_rate"])):
            row = self.web_daily.loc[date]
            return {"source": "Signal web archivé (tweets Kaggle du jour)", "clinical_rate": float(row["clinical_rate"]),
                    "baseline_rate": float(self.web_daily["clinical_rate"].median()),
                    "alert": bool(row.get("alert", False)), "per_class": None, "probs": None}
        return {"source": "Aucun signal web disponible pour cette date", "alert": False, "clinical_rate": None}

    # -- full run -------------------------------------------------------------
    def run(self, country: str, date, tweets: list[str] | None = None) -> AgentReport:
        date = pd.Timestamp(date)
        g = self.panel[self.panel["location"] == country]
        g = g[g["date"] <= date].dropna(subset=["hosp_pm"])
        if g.empty:
            raise ValueError("Pas de données hospitalières pour ce pays à cette date.")
        state = g.iloc[-1].to_dict()
        rep = AgentReport(country=country, date=date, state=state)
        cur = risk_level(state["hosp_pm"])
        rep.steps.append({"name": "1. Observer", "detail":
                          f"{state['hosp_pm']:.0f} patients hospitalisés / million "
                          f"(niveau actuel : {RISK_LABELS[cur]}), {state['cases_pm']:.0f} cas / million / jour."})

        web = self.listen(tweets, date)
        rep.web = web
        if web.get("clinical_rate") is None:
            rep.steps.append({"name": "2. Écouter le web", "detail": web["source"] + "."})
        else:
            rep.steps.append({"name": "2. Écouter le web", "detail":
                              f"{web['source']} : {web['clinical_rate'] * 100:.1f} % de tweets avec symptômes "
                              f"(référence {web['baseline_rate'] * 100:.1f} %) → "
                              + ("ALERTE signal faible" if web["alert"] else "pas d'anomalie")})

        fc = self.forecaster.forecast(g[["date", "hosp_pm", "cases_pm"]], date)
        rep.forecast = fc
        rising = False
        if fc is not None:
            end = float(fc["forecast_hosp_pm"].iloc[-1])
            change = end / max(state["hosp_pm"], 1.0) - 1
            rising = change > 0.25
            rep.steps.append({"name": "3. Prévoir (LSTM)", "detail":
                              f"Hospitalisations prévues à J+14 : {end:.0f} / million ({change * 100:+.0f} %)."})
        else:
            rep.steps.append({"name": "3. Prévoir (LSTM)", "detail": "Historique insuffisant (28 jours requis)."})

        lvl, proba = self.recommender.predict(state)
        rep.tree_level, rep.tree_proba = lvl, proba
        rep.steps.append({"name": "4. Évaluer (arbre de décision)", "detail":
                          f"Niveau de risque prévu à J+14 : {RISK_LABELS[lvl]} (confiance {proba[lvl] * 100:.0f} %).",
                          "path": self.recommender.decision_path(state)})

        final = lvl
        reasons = []
        if web.get("alert"):
            reasons.append("alerte du signal web")
        if rising:
            reasons.append("vague montante prévue par le LSTM")
        if reasons and final < 3:
            final += 1
        rep.final_level = final
        rep.measures = self.recommender.measures(final, state)
        rep.steps.append({"name": "5. Décider", "detail":
                          f"Niveau retenu : {RISK_LABELS[final]}"
                          + (f" (relevé d'un cran : {', '.join(reasons)})" if final != lvl else "") + "."})
        return rep
