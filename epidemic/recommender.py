"""Decision tree that recommends barrier measures.

The tree predicts the *hospital risk level in 14 days* (Vigilance / Modéré /
Élevé / Critique) from today's epidemic indicators. Each level is mapped to a
bundle of barrier measures, then complemented by targeted rules (vaccination,
testing, hospital capacity). A decision tree is used because its rules can be
read and justified to decision-makers: the app shows the exact path taken.

Evaluation holds out whole countries (generalisation to unseen countries) and
compares with the "level stays the same" persistence baseline.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.tree import DecisionTreeClassifier, export_text

from .config import RISK_LABELS, RISK_THRESHOLDS, SEED, TREE_DIR, TREE_LEAD_DAYS

FEATURES = [
    "hosp_pm", "hosp_growth_7d", "icu_pm", "cases_pm", "cases_growth_7d",
    "reproduction_rate", "positive_rate", "fully_vaccinated_pct",
    "aged_65_older", "hospital_beds_per_thousand",
]
FEATURE_LABELS_FR = {
    "hosp_pm": "Patients hospitalisés / million",
    "hosp_growth_7d": "Évolution hospitalisations sur 7 j (%)",
    "icu_pm": "Patients en réanimation / million",
    "cases_pm": "Nouveaux cas / million (moy. 7 j)",
    "cases_growth_7d": "Évolution des cas sur 7 j (%)",
    "reproduction_rate": "Taux de reproduction R",
    "positive_rate": "Taux de positivité des tests",
    "fully_vaccinated_pct": "Population complètement vaccinée (%)",
    "aged_65_older": "Population de 65 ans et plus (%)",
    "hospital_beds_per_thousand": "Lits d'hôpital / 1000 hab.",
}

MEASURES = {
    0: [
        "Maintenir les gestes barrières de base : lavage des mains, tousser dans le coude.",
        "Aérer régulièrement les lieux clos (10 min toutes les heures).",
        "Surveillance épidémiologique et veille des signaux web (réseaux sociaux).",
    ],
    1: [
        "Port du masque recommandé dans les transports et lieux clos très fréquentés.",
        "Isolement immédiat des personnes symptomatiques et dépistage des contacts.",
        "Protection renforcée des personnes vulnérables (EHPAD, personnes âgées).",
        "Mise à disposition de gel hydroalcoolique dans les lieux recevant du public.",
    ],
    2: [
        "Port du masque obligatoire dans les lieux clos publics.",
        "Distanciation physique (1 m minimum) et jauges dans les commerces et événements.",
        "Télétravail fortement recommandé (2 à 3 jours / semaine).",
        "Limitation des rassemblements (≤ 50 personnes en intérieur).",
        "Protocole sanitaire renforcé dans les écoles (groupes, aération, capteurs CO₂).",
    ],
    3: [
        "Plan blanc hospitalier : déprogrammation des soins non urgents, renforts.",
        "Télétravail généralisé lorsque c'est possible.",
        "Fermeture temporaire des lieux à risque (bars, salles de sport, discothèques).",
        "Couvre-feu ou confinement localisé dans les zones les plus touchées.",
        "Interdiction des grands rassemblements.",
    ],
}


def add_features(panel: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for loc, g in panel.groupby("location"):
        g = g.sort_values("date").set_index("date").asfreq("D")
        g["location"] = loc
        g["hosp_growth_7d"] = (g["hosp_pm"] / g["hosp_pm"].shift(7).clip(lower=1) - 1) * 100
        g["cases_growth_7d"] = (g["cases_pm"] / g["cases_pm"].shift(7).clip(lower=1) - 1) * 100
        g["hosp_future"] = g["hosp_pm"].shift(-TREE_LEAD_DAYS)
        parts.append(g.reset_index())
    return pd.concat(parts, ignore_index=True)


def to_level(x):
    return np.digitize(np.asarray(x, dtype=float), RISK_THRESHOLDS)


def train(panel: pd.DataFrame, out_dir: Path = TREE_DIR, log=print) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = add_features(panel).dropna(subset=["hosp_pm", "hosp_future", "hosp_growth_7d", "cases_pm"])
    df["target"] = to_level(df["hosp_future"])
    df["current_level"] = to_level(df["hosp_pm"])
    X, y, groups = df[FEATURES], df["target"].to_numpy(), df["location"].to_numpy()

    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
    tr, te = next(gss.split(X, y, groups))
    tree = DecisionTreeClassifier(max_depth=5, min_samples_leaf=60, class_weight="balanced", random_state=SEED)
    tree.fit(X.iloc[tr], y[tr])
    pred = tree.predict(X.iloc[te])
    base = df["current_level"].to_numpy()[te]

    # The interesting cases: level changes within 14 days
    changed = y[te] != base
    metrics = {
        "n_train": int(len(tr)), "n_test": int(len(te)),
        "test_countries": sorted(set(groups[te])),
        "tree": {"accuracy": float(accuracy_score(y[te], pred)), "macro_f1": float(f1_score(y[te], pred, average="macro")),
                 "accuracy_on_level_changes": float((pred[changed] == y[te][changed]).mean())},
        "persistence": {"accuracy": float(accuracy_score(y[te], base)), "macro_f1": float(f1_score(y[te], base, average="macro")),
                        "accuracy_on_level_changes": 0.0},
        "n_level_changes_test": int(changed.sum()),
        "confusion_matrix": confusion_matrix(y[te], pred, labels=[0, 1, 2, 3]).tolist(),
        "feature_importance": dict(zip(FEATURES, map(float, tree.feature_importances_))),
        "labels": RISK_LABELS,
    }
    log(f"Tree accuracy={metrics['tree']['accuracy']:.3f} (persistence {metrics['persistence']['accuracy']:.3f}); "
        f"on level changes: {metrics['tree']['accuracy_on_level_changes']:.3f}")
    # refit on all countries for deployment
    tree.fit(X, y)
    joblib.dump(tree, out_dir / "tree.joblib")
    (out_dir / "rules.txt").write_text(export_text(tree, feature_names=FEATURES, decimals=1))
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


class MeasureRecommender:
    def __init__(self, model_dir: Path = TREE_DIR):
        self.tree: DecisionTreeClassifier = joblib.load(model_dir / "tree.joblib")

    def predict(self, row: dict) -> tuple[int, np.ndarray]:
        x = pd.DataFrame([{f: row.get(f, np.nan) for f in FEATURES}])
        proba = self.tree.predict_proba(x)[0]
        full = np.zeros(4)
        full[self.tree.classes_] = proba
        return int(full.argmax()), full

    def decision_path(self, row: dict) -> list[str]:
        x = pd.DataFrame([{f: row.get(f, np.nan) for f in FEATURES}])
        t = self.tree.tree_
        node_ids = self.tree.decision_path(x).indices
        rules = []
        for n in node_ids:
            if t.children_left[n] == t.children_right[n]:
                continue
            f = FEATURES[t.feature[n]]
            v = x.iloc[0][f]
            thr = t.threshold[n]
            if pd.isna(v):
                rules.append(f"{FEATURE_LABELS_FR[f]} : inconnu (branche par défaut)")
            else:
                sign = "≤" if v <= thr else ">"
                rules.append(f"{FEATURE_LABELS_FR[f]} = {v:.1f}  {sign}  {thr:.1f}")
        return rules

    @staticmethod
    def measures(level: int, row: dict) -> list[str]:
        out = list(MEASURES[level])
        if level >= 1:  # the basic barrier gestures always stay in force
            out = MEASURES[0][:2] + out
        vacc = row.get("fully_vaccinated_pct") or 0
        if vacc < 60 and row.get("date", pd.Timestamp("2021-01-01")) >= pd.Timestamp("2020-12-15"):
            out.append(f"Accélérer la vaccination (seulement {vacc:.0f} % de la population complètement vaccinée).")
        pr = row.get("positive_rate")
        if pr is not None and not pd.isna(pr) and pr > 0.10:
            out.append(f"Renforcer le dépistage : taux de positivité élevé ({pr * 100:.0f} % > 10 %).")
        hg = row.get("hosp_growth_7d")
        if hg is not None and not pd.isna(hg) and hg > 20:
            out.append(f"Anticiper la capacité hospitalière : hospitalisations +{hg:.0f} % en 7 jours.")
        return out
