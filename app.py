"""Projet 17 — Modélisation & Réponse aux Épidémies Virales (Streamlit).

Lancer :  streamlit run app.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from epidemic import lexicon
from epidemic.config import (EARLY_WARNING, EPI_PANEL, JHU_DAILY, LSTM_DIR, RISK_COLORS, RISK_LABELS,
                             RISK_THRESHOLDS, TRANSFORMER_DIR, TREE_DIR, TWEET_SAMPLES, WEB_DAILY, risk_level)

st.set_page_config(page_title="Projet 17 · Épidémies virales", page_icon="🦠", layout="wide")

CLASS_COLORS = {"fever": "#d62728", "respiratory": "#1f77b4", "pneumonia": "#9467bd",
                "general": "#ff7f0e", "symptom_talk": "#7f7f7f"}


# --------------------------------------------------------------------------- #
# Cached loaders
# --------------------------------------------------------------------------- #
@st.cache_data
def load_web():
    d = pd.read_csv(WEB_DAILY, parse_dates=["date"]).set_index("date")
    return d


@st.cache_data
def load_jhu():
    return pd.read_csv(JHU_DAILY, parse_dates=["date"]).set_index("date")


@st.cache_data
def load_samples():
    return pd.read_csv(TWEET_SAMPLES, parse_dates=["date"])


@st.cache_data
def load_panel():
    return pd.read_csv(EPI_PANEL, parse_dates=["date"])


@st.cache_data
def load_json(path):
    return json.loads(path.read_text())


@st.cache_resource
def get_extractor():
    from epidemic.text_transformer import SymptomExtractor
    return SymptomExtractor(TRANSFORMER_DIR)


@st.cache_resource
def get_forecaster():
    from epidemic.hospital_lstm import HospForecaster
    return HospForecaster(LSTM_DIR)


@st.cache_resource
def get_recommender():
    from epidemic.recommender import MeasureRecommender
    return MeasureRecommender(TREE_DIR)


@st.cache_resource
def get_agent():
    from epidemic.agent import EpidemicAgent
    return EpidemicAgent(load_panel(), get_forecaster(), get_recommender(), get_extractor(), load_web())


def risk_badge(level: int, prefix: str = "") -> str:
    return (f"<span style='background:{RISK_COLORS[level]};color:white;padding:4px 12px;border-radius:12px;"
            f"font-weight:600'>{prefix}{RISK_LABELS[level]}</span>")


def add_risk_bands(fig, ymax):
    edges = [0] + RISK_THRESHOLDS + [max(ymax, RISK_THRESHOLDS[-1] * 1.2)]
    for i in range(4):
        fig.add_hrect(y0=edges[i], y1=edges[i + 1], fillcolor=RISK_COLORS[i], opacity=0.07, line_width=0)


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def page_home():
    st.title("🦠 Modélisation & Réponse aux Épidémies Virales")
    st.markdown(
        "**Objectif :** anticiper les vagues épidémiques en croisant les **données hospitalières** "
        "et les **signaux faibles du web** (tweets), puis recommander des **mesures barrières**."
    )
    web, panel = load_web(), load_panel()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tweets analysés", f"{int(web['tweets'].sum()):,}".replace(",", " "))
    c2.metric("Tweets avec symptômes", f"{int(web['clinical'].sum()):,}".replace(",", " "))
    c3.metric("Pays (données hospitalières)", panel["location"].nunique())
    c4.metric("Jours-pays", f"{len(panel):,}".replace(",", " "))

    st.subheader("Architecture")
    st.graphviz_chart("""
digraph {
  rankdir=LR; node [shape=box style="rounded,filled" fontname=Helvetica fillcolor="#f3f6fb"];
  tw [label="Tweets COVID-19\\n(Kaggle, 196k)"]; tr [label="Transformer\\nextraction de symptômes" fillcolor="#e3ecff"];
  ws [label="Signal web quotidien\\n+ alertes"]; hosp [label="Hospitalisations, cas\\n(OWID, JHU)"];
  vac [label="Vaccination\\n(Kaggle)"]; lstm [label="LSTM\\nprévision J+14" fillcolor="#e3ecff"];
  dt [label="Arbre de décision\\nniveau de risque" fillcolor="#e3ecff"]; ag [label="Agent\\nrecommandations" fillcolor="#ffe9d6"];
  tw -> tr -> ws -> ag; hosp -> lstm -> ag; hosp -> dt; vac -> dt; dt -> ag;
}""")
    st.subheader("Données")
    st.markdown("""
| Source | Contenu | Utilisation |
|---|---|---|
| Kaggle *COVID-19 Tweets* (tariqsays) | 196k tweets, 10 janv. – 28 févr. 2020, multilingue | Transformer → signal web |
| Kaggle *COVID-19 World Vaccination Progress* | % de population vaccinée par pays | Variable de l'arbre de décision |
| Our World in Data | Patients hospitalisés / en réanimation, R, positivité | Cible du LSTM, variables de l'arbre |
| JHU CSSE | Cas confirmés quotidiens | Entrée du LSTM, comparaison signal web |
""")
    st.info("Utilisez le menu à gauche. La page **🤖 Agent** enchaîne les trois modèles pour une démonstration complète.")


def page_web():
    st.title("📱 Signaux web — Transformer")
    m = load_json(TRANSFORMER_DIR / "metrics.json")
    tab1, tab2, tab3 = st.tabs(["Analyser un tweet", "Signal quotidien", "Modèle & évaluation"])

    with tab1:
        ext = get_extractor()
        examples = {
            "Personnel (anglais)": "Been in bed for 3 days, high fever and a dry cough that won't stop. Should I get tested?",
            "Sans mot-clé (contexte)": "I can't stop shaking and my chest feels tight every time I climb the stairs",
            "Espagnol": "Mi madre tiene fiebre y tos desde el lunes, estamos muy preocupados",
            "Français": "Toux sèche et grosse fatigue depuis mon retour de voyage, je reste chez moi",
            "Actualité (pas de symptôme)": "Stock markets fall as China extends the Lunar New Year holiday",
        }
        pick = st.selectbox("Exemples", list(examples))
        text = st.text_area("Tweet", examples[pick], height=90)
        if text.strip():
            probs = ext.predict([text])[0]
            df = pd.DataFrame({"Classe": [lexicon.CLASS_LABELS_FR[c] for c in lexicon.SYMPTOM_CLASSES],
                               "Probabilité": probs, "c": lexicon.SYMPTOM_CLASSES})
            fig = px.bar(df, x="Probabilité", y="Classe", orientation="h", range_x=[0, 1],
                         color="c", color_discrete_map=CLASS_COLORS)
            fig.add_vline(x=0.5, line_dash="dash")
            fig.update_layout(showlegend=False, height=260, margin=dict(l=0, r=0, t=10, b=0), yaxis_title=None)
            c1, c2 = st.columns([3, 2])
            c1.plotly_chart(fig, use_container_width=True)
            lex = lexicon.weak_labels(text.lower())
            c2.markdown("**Lexique (étiquettes faibles)**")
            c2.write(", ".join(lexicon.CLASS_LABELS_FR[c] for c, v in zip(lexicon.SYMPTOM_CLASSES, lex) if v)
                     or "_aucun mot-clé trouvé_")
            toks, imp = ext.token_importance(text)
            if len(toks):
                c2.markdown("**Tokens les plus influents (occlusion)**")
                mx = max(float(imp.max()), 1e-6)
                html = " ".join(
                    f"<span style='background:rgba(214,39,40,{v / mx:.2f});padding:1px 3px;border-radius:3px'>"
                    f"{t}</span>" for t, v in zip(toks, imp))
                c2.markdown(html, unsafe_allow_html=True)

    with tab2:
        web = load_web()
        classes = st.multiselect("Classes", lexicon.SYMPTOM_CLASSES, default=["fever", "respiratory", "pneumonia", "general"],
                                 format_func=lambda c: lexicon.CLASS_LABELS_FR[c])
        rates = (web[[f"{c}_rate" for c in classes]] * 100).rename(columns=lambda c: c[:-5])
        long = rates.reset_index().melt("date", var_name="classe", value_name="% des tweets")
        fig = px.line(long, x="date", y="% des tweets", color="classe", color_discrete_map=CLASS_COLORS,
                      title="Part des tweets du jour détectés par le Transformer (jours ≥ 50 tweets)")
        st.plotly_chart(fig, use_container_width=True)
        fig2 = go.Figure()
        fig2.add_bar(x=web.index, y=web["tweets"], name="Volume total", marker_color="#c7d3e6")
        fig2.add_scatter(x=web.index, y=web["clinical_rate"] * 100, name="% avec symptômes", yaxis="y2",
                         line=dict(color="#d62728"))
        fig2.update_layout(title="Volume de tweets et part de tweets avec symptômes",
                           yaxis2=dict(overlaying="y", side="right", title="%"), legend=dict(orientation="h"))
        st.plotly_chart(fig2, use_container_width=True)

        st.markdown("**Exemples de tweets détectés**")
        s = load_samples()
        c = st.selectbox("Classe", lexicon.SYMPTOM_CLASSES, format_func=lambda c: lexicon.CLASS_LABELS_FR[c])
        show = s[s["top_class"] == c].sort_values(f"p_{c}", ascending=False).head(25)
        st.dataframe(show[["date", "Language", "Text", f"p_{c}"]].rename(columns={f"p_{c}": "probabilité"}),
                     use_container_width=True, hide_index=True)

    with tab3:
        st.markdown(f"""
**Architecture :** tokenizer BPE multilingue ({m['config']['vocab_size']} sous-mots, entraîné sur le corpus) →
embeddings + positions → **{m['config']['n_layers']} couches d'encodeur Transformer** ({m['config']['n_heads']} têtes
d'attention, d={m['config']['d_model']}) → pooling [CLS] + moyenne → 5 sorties sigmoïdes (multi-label).

**Supervision faible :** les étiquettes viennent d'un lexique multilingue de symptômes (8 langues). Pendant
l'entraînement, les mots-clés sont **supprimés aléatoirement** de la moitié des exemples : le modèle doit apprendre
le *contexte*, et pas seulement les mots-clés.
""")
        c1, c2, c3 = st.columns(3)
        c1.metric("Macro-F1 (tweets de test)", f"{m['macro_f1']:.3f}")
        c2.metric("Rappel sans mots-clés", f"{m['context_only_any_recall'] * 100:.1f} %",
                  help="Tweets positifs dont tous les mots-clés ont été supprimés. Le lexique obtient 0 % par construction.")
        c3.metric("Faux positifs (tweets négatifs)", f"{m['false_positive_rate_on_negatives'] * 100:.1f} %")
        pc = pd.DataFrame(m["per_class"]).T
        pc.index = [lexicon.CLASS_LABELS_FR[c] for c in pc.index]
        st.dataframe(pc.style.format({"precision": "{:.3f}", "recall": "{:.3f}", "f1": "{:.3f}",
                                      "context_only_recall": "{:.3f}", "support": "{:.0f}"}),
                     use_container_width=True)
        h = pd.DataFrame(m["history"])
        st.plotly_chart(px.line(h, x="epoch", y=["train_loss", "val_macro_f1"], markers=True,
                                title="Courbes d'apprentissage"), use_container_width=True)


def page_early():
    st.title("📡 Alerte précoce — le web devance-t-il les chiffres officiels ?")
    web, jhu, ew = load_web(), load_jhu(), load_json(EARLY_WARNING)
    target = st.radio("Cas confirmés (JHU)", ["new_world", "new_china", "new_outside_china"], horizontal=True,
                      format_func={"new_world": "Monde", "new_china": "Chine",
                                   "new_outside_china": "Hors Chine"}.get)
    df = web[["tweets", "clinical_rate", "zscore", "alert"]].join(jhu[[target]], how="outer").loc["2020-01-10":"2020-03-15"]
    fig = go.Figure()
    fig.add_scatter(x=df.index, y=df["clinical_rate"] * 100, name="% de tweets avec symptômes (Transformer)",
                    line=dict(color="#d62728", width=3), connectgaps=False)
    fig.add_scatter(x=df.index, y=df[target], name="Nouveaux cas confirmés", yaxis="y2", line=dict(color="#1f77b4"))
    al = df[df["alert"] == True]  # noqa: E712
    fig.add_scatter(x=al.index, y=al["clinical_rate"] * 100, mode="markers", name="Alerte (z ≥ 2)",
                    marker=dict(size=12, symbol="triangle-up", color="black"))
    fig.update_layout(yaxis=dict(title="% des tweets du jour"), yaxis2=dict(overlaying="y", side="right", title="cas / jour"),
                      legend=dict(orientation="h"), height=450)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("On utilise la **part** de tweets avec symptômes, pas leur nombre : le volume collecté varie de 0 à "
               "45 000 tweets/jour pour des raisons techniques (collecte), sans lien avec l'épidémie. Les jours avec "
               "moins de 50 tweets sont exclus. Les tweets s'arrêtent le 28 févr. 2020 ; le pic de cas en Chine du "
               "13 févr. correspond à un changement de définition des cas.")
    with st.expander("Volume de tweets collectés par jour"):
        st.plotly_chart(px.bar(df.reset_index(), x="date", y="tweets").update_layout(height=250),
                        use_container_width=True)

    e = ew[target]
    ll = pd.DataFrame(e["table"])
    c1, c2 = st.columns([2, 1])
    fig2 = px.bar(ll, x="lag_days", y="corr", title="Corrélation croisée des taux de croissance",
                  labels={"lag_days": "décalage (jours) — positif = le web devance les cas", "corr": "corrélation"})
    fig2.update_traces(marker_color=["#d62728" if l == e["best_lag"] else "#9bb3d4" for l in ll["lag_days"]])
    c1.plotly_chart(fig2, use_container_width=True)
    c2.metric("Meilleur décalage", f"{e['best_lag']:+d} jours", f"r = {e['best_corr']:.2f}", delta_color="off")
    if e["best_lag"] > 0 and e["best_corr"] >= 0.3:
        verdict = (f"La part de tweets de symptômes **précède** la croissance des cas d'environ {e['best_lag']} jours.")
    elif e["best_corr"] < 0.3:
        verdict = ("**Pas d'avance nette détectée** : la corrélation est faible (r < 0,3). Sur cette période, le signal "
                   "web évolue à peu près en même temps que les cas officiels.")
    else:
        verdict = "Le signal web **suit** la croissance des cas (décalage négatif) plutôt qu'il ne la précède."
    c2.markdown(verdict + "\n\nUn décalage **positif** signifierait que le web devance les cas. "
                "⚠️ Seulement ~35 jours exploitables : c'est un indice, pas une preuve statistique.")
    c2.markdown("**Jours d'alerte détectés :** " + (", ".join(ew["alert_dates"]) or "aucun"))


def page_lstm():
    st.title("🏥 Courbe des hospitalisations — LSTM")
    panel, m = load_panel(), load_json(LSTM_DIR / "metrics.json")
    fc_model = get_forecaster()
    countries = sorted(panel["location"].unique())
    c1, c2 = st.columns([1, 2])
    country = c1.selectbox("Pays", countries, index=countries.index("France") if "France" in countries else 0)
    g = panel[panel["location"] == country].dropna(subset=["hosp_pm"])
    dmin, dmax = g["date"].min() + pd.Timedelta(days=35), g["date"].max()
    default = min(pd.Timestamp("2022-07-01"), dmax)
    as_of = c2.slider("Date de prévision", dmin.to_pydatetime(), dmax.to_pydatetime(), default.to_pydatetime(),
                      format="YYYY-MM-DD")
    fc = fc_model.forecast(g[["date", "hosp_pm", "cases_pm"]], pd.Timestamp(as_of))
    hist = g[(g["date"] > pd.Timestamp(as_of) - pd.Timedelta(days=120)) & (g["date"] <= pd.Timestamp(as_of) + pd.Timedelta(days=14))]
    fig = go.Figure()
    ymax = float(max(hist["hosp_pm"].max(), fc["forecast_hosp_pm"].max() if fc is not None else 0))
    add_risk_bands(fig, ymax * 1.1)
    past = hist[hist["date"] <= pd.Timestamp(as_of)]
    fut = hist[hist["date"] > pd.Timestamp(as_of)]
    fig.add_scatter(x=past["date"], y=past["hosp_pm"], name="Observé", line=dict(color="#333"))
    fig.add_scatter(x=fut["date"], y=fut["hosp_pm"], name="Réel (non vu par le modèle)", line=dict(color="#333", dash="dot"))
    if fc is not None:
        fig.add_scatter(x=fc["date"], y=fc["forecast_hosp_pm"], name="Prévision LSTM", line=dict(color="#d62728", width=3))
    fig.add_vline(x=pd.Timestamp(as_of), line_dash="dash")
    fig.update_layout(yaxis_title="patients hospitalisés / million", height=460, legend=dict(orientation="h"),
                      yaxis_range=[0, ymax * 1.1])
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Évaluation (période de test : à partir de mai 2022, jamais vue pendant l'entraînement)")
    rows = []
    for k, name in [("lstm", "LSTM"), ("linear_trend", "Tendance linéaire"), ("persistence", "Persistance")]:
        rows.append({"Modèle": name, "MAE J+7": m[k]["mae_h7"], "MAE J+14": m[k]["mae_h14"],
                     "Erreur relative médiane J+14": m[k]["mape_h14"] * 100})
    st.dataframe(pd.DataFrame(rows).style.format({"MAE J+7": "{:.1f}", "MAE J+14": "{:.1f}",
                                                  "Erreur relative médiane J+14": "{:.1f} %"}),
                 hide_index=True, use_container_width=True)
    st.caption(f"MAE en patients / million. {m['n_test']} fenêtres de test, {len(m['countries'])} pays. "
               f"Direction de la tendance à J+14 correctement prédite : LSTM "
               f"{m['direction_accuracy_h14']['lstm'] * 100:.0f} %, tendance linéaire "
               f"{m['direction_accuracy_h14']['linear_trend'] * 100:.0f} %.")
    with st.expander("Architecture et entraînement"):
        st.markdown("""
- **Entrées (28 jours) :** log(hospitalisés/M), log(cas/M), variations sur 7 jours de ces deux séries
- **Sortie :** 14 valeurs = variation logarithmique des hospitalisations de J+1 à J+14 (un seul modèle pour tous les pays)
- **Réseau :** LSTM 2 couches (64 unités) → couche dense → 14 sorties ; perte de Huber, AdamW, *early stopping* sur validation
- **Découpage temporel :** entraînement < avril 2022, validation = 10 % les plus récents de l'entraînement, test ≥ mai 2022
""")
        h = pd.DataFrame(m["history"])
        st.plotly_chart(px.line(h, x="epoch", y=["train_loss", "val_loss"], markers=True), use_container_width=True)


def page_tree():
    st.title("🌳 Recommandation des mesures barrières — Arbre de décision")
    m = load_json(TREE_DIR / "metrics.json")
    rec = get_recommender()
    from epidemic.recommender import FEATURE_LABELS_FR, FEATURES, MEASURES

    tab1, tab2, tab3 = st.tabs(["Simulateur", "Évaluation", "Règles de l'arbre"])
    with tab1:
        st.markdown("Réglez les indicateurs du jour : l'arbre prédit le **niveau de risque hospitalier dans 14 jours**.")
        c1, c2, c3 = st.columns(3)
        row = {
            "hosp_pm": c1.slider(FEATURE_LABELS_FR["hosp_pm"], 0, 1000, 90),
            "hosp_growth_7d": c1.slider(FEATURE_LABELS_FR["hosp_growth_7d"], -60, 150, 25),
            "icu_pm": c1.slider(FEATURE_LABELS_FR["icu_pm"], 0, 150, 10),
            "cases_pm": c2.slider(FEATURE_LABELS_FR["cases_pm"], 0, 5000, 600),
            "cases_growth_7d": c2.slider(FEATURE_LABELS_FR["cases_growth_7d"], -60, 200, 40),
            "reproduction_rate": c2.slider(FEATURE_LABELS_FR["reproduction_rate"], 0.5, 2.0, 1.2, 0.05),
            "positive_rate": c3.slider(FEATURE_LABELS_FR["positive_rate"], 0.0, 0.5, 0.12, 0.01),
            "fully_vaccinated_pct": c3.slider(FEATURE_LABELS_FR["fully_vaccinated_pct"], 0, 100, 40),
            "aged_65_older": c3.slider(FEATURE_LABELS_FR["aged_65_older"], 5.0, 25.0, 19.0, 0.5),
            "hospital_beds_per_thousand": c3.slider(FEATURE_LABELS_FR["hospital_beds_per_thousand"], 1.0, 9.0, 5.0, 0.5),
            "date": pd.Timestamp("2021-06-01"),
        }
        lvl, proba = rec.predict(row)
        a, b = st.columns([1, 2])
        a.markdown("Niveau de risque prévu à J+14", unsafe_allow_html=True)
        a.markdown(risk_badge(lvl), unsafe_allow_html=True)
        a.plotly_chart(px.bar(x=RISK_LABELS, y=proba, color=RISK_LABELS, color_discrete_sequence=RISK_COLORS,
                              labels={"x": "", "y": "probabilité"}).update_layout(showlegend=False, height=250,
                                                                                   margin=dict(t=10)),
                       use_container_width=True)
        b.markdown("**Mesures recommandées**")
        for mes in rec.measures(lvl, row):
            b.markdown(f"- {mes}")
        b.markdown("**Chemin de décision**")
        for r in rec.decision_path(row):
            b.markdown(f"- `{r}`")

    with tab2:
        c1, c2, c3 = st.columns(3)
        c1.metric("Exactitude (pays jamais vus)", f"{m['tree']['accuracy'] * 100:.1f} %",
                  f"{(m['tree']['accuracy'] - m['persistence']['accuracy']) * 100:+.1f} pts vs persistance")
        c2.metric("Macro-F1", f"{m['tree']['macro_f1']:.3f}", f"persistance : {m['persistence']['macro_f1']:.3f}",
                  delta_color="off")
        c3.metric("Changements de niveau anticipés", f"{m['tree']['accuracy_on_level_changes'] * 100:.1f} %",
                  f"sur {m['n_level_changes_test']} changements (persistance : 0 %)", delta_color="off")
        st.caption("Test : " + ", ".join(m["test_countries"]) + ". *Persistance* = « le niveau ne change pas dans 14 jours ».")
        cm = np.array(m["confusion_matrix"])
        st.plotly_chart(px.imshow(cm, x=RISK_LABELS, y=RISK_LABELS, text_auto=True, color_continuous_scale="Blues",
                                  labels=dict(x="Prédit", y="Réel", color="jours")).update_layout(
            title="Matrice de confusion (test)"), use_container_width=True)
        fi = pd.Series(m["feature_importance"]).rename(FEATURE_LABELS_FR).sort_values()
        st.plotly_chart(px.bar(fi, orientation="h", title="Importance des variables").update_layout(
            showlegend=False, yaxis_title=None, xaxis_title=None), use_container_width=True)
    with tab3:
        st.markdown("**Niveaux** (patients hospitalisés / million dans 14 jours) : "
                    f"Vigilance < {RISK_THRESHOLDS[0]:.0f} ≤ Modéré < {RISK_THRESHOLDS[1]:.0f} ≤ Élevé < "
                    f"{RISK_THRESHOLDS[2]:.0f} ≤ Critique")
        for lvl_, ms in MEASURES.items():
            with st.expander(f"Mesures — {RISK_LABELS[lvl_]}"):
                for x in ms:
                    st.markdown(f"- {x}")
        st.code((TREE_DIR / "rules.txt").read_text(), language="text")


def page_agent():
    st.title("🤖 Agent de réponse épidémique")
    st.markdown("L'agent **observe** la situation, **écoute** le web, **prévoit** (LSTM), **évalue** (arbre de décision) "
                "puis **décide** des mesures barrières.")
    panel, agent = load_panel(), get_agent()
    countries = sorted(panel["location"].unique())
    c1, c2 = st.columns([1, 2])
    country = c1.selectbox("Pays", countries, index=countries.index("Italy") if "Italy" in countries else 0)
    g = panel[panel["location"] == country].dropna(subset=["hosp_pm"])
    dmin, dmax = g["date"].min() + pd.Timedelta(days=35), g["date"].max()
    default = min(max(pd.Timestamp("2020-10-15"), dmin), dmax)
    date = c2.slider("Date", dmin.to_pydatetime(), dmax.to_pydatetime(), default.to_pydatetime(), format="YYYY-MM-DD")
    tweets_txt = st.text_area(
        "Tweets récents à analyser (un par ligne, optionnel)",
        "high fever and coughing all night, can't breathe properly\nmy whole family is sick with fever since sunday\n"
        "hospital in our town is full, ambulances waiting outside\nsore throat and headache, staying home today\n"
        "lost my sense of smell, getting tested tomorrow\nnew cafe opened downtown, great coffee",
        height=140)
    tweets = [t for t in tweets_txt.splitlines() if t.strip()]
    if st.button("▶ Lancer l'agent", type="primary"):
        st.session_state["agent_run"] = (country, pd.Timestamp(date), tuple(tweets))
    if "agent_run" not in st.session_state:
        return
    country, date, tweets = st.session_state["agent_run"]
    rep = agent.run(country, date, list(tweets) or None)

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Raisonnement de l'agent")
        for s in rep.steps:
            st.markdown(f"**{s['name']}** — {s['detail']}")
            if "path" in s:
                with st.expander("Chemin de décision de l'arbre"):
                    for r in s["path"]:
                        st.markdown(f"- `{r}`")
        g2 = g[(g["date"] > date - pd.Timedelta(days=90)) & (g["date"] <= date + pd.Timedelta(days=14))]
        fig = go.Figure()
        ymax = float(max(g2["hosp_pm"].max(), rep.forecast["forecast_hosp_pm"].max() if rep.forecast is not None else 0))
        add_risk_bands(fig, ymax * 1.1)
        fig.add_scatter(x=g2[g2.date <= date]["date"], y=g2[g2.date <= date]["hosp_pm"], name="Observé", line=dict(color="#333"))
        fig.add_scatter(x=g2[g2.date > date]["date"], y=g2[g2.date > date]["hosp_pm"], name="Réel",
                        line=dict(color="#333", dash="dot"))
        if rep.forecast is not None:
            fig.add_scatter(x=rep.forecast["date"], y=rep.forecast["forecast_hosp_pm"], name="LSTM",
                            line=dict(color="#d62728", width=3))
        fig.update_layout(height=330, margin=dict(t=10), legend=dict(orientation="h"), yaxis_range=[0, ymax * 1.1],
                          yaxis_title="hospitalisés / million")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Décision")
        st.markdown(risk_badge(rep.final_level, "Niveau : "), unsafe_allow_html=True)
        st.markdown("")
        for mes in rep.measures:
            st.markdown(f"- {mes}")
        if rep.web and rep.web.get("probs") is not None:
            st.markdown("**Tweets analysés**")
            probs = rep.web["probs"]
            st.dataframe(pd.DataFrame({"tweet": list(tweets),
                                       "symptôme": [lexicon.CLASS_LABELS_FR[lexicon.SYMPTOM_CLASSES[int(p[:4].argmax())]]
                                                    if p[:4].max() >= 0.5 else "—" for p in probs],
                                       "p": probs[:, :4].max(1)}), hide_index=True, use_container_width=True)
    st.caption("Outil pédagogique d'aide à la décision — ne remplace pas l'avis des autorités sanitaires.")


pg = st.navigation([
    st.Page(page_home, title="Accueil", icon="🏠", default=True),
    st.Page(page_web, title="Signaux web (Transformer)", icon="📱", url_path="web"),
    st.Page(page_early, title="Alerte précoce", icon="📡", url_path="alerte"),
    st.Page(page_lstm, title="Hospitalisations (LSTM)", icon="🏥", url_path="lstm"),
    st.Page(page_tree, title="Mesures barrières (Arbre)", icon="🌳", url_path="arbre"),
    st.Page(page_agent, title="Agent", icon="🤖", url_path="agent"),
])
pg.run()
