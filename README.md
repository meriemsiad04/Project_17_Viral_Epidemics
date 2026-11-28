# Projet 17 — Modélisation & Réponse aux Épidémies Virales

A Streamlit app that tries to **anticipate epidemic waves** by combining **hospital data** with **weak web signals**
(tweets), then **recommends barrier measures**. The UI is in French.

| Technique (assignment) | What it does here | Data |
|---|---|---|
| **Transformer** | Extracts 5 symptom classes from multilingual tweets → daily web signal | Kaggle *COVID-19 Tweets* (tariqsays) |
| **LSTM** | Forecasts the hospitalisation curve 14 days ahead | OWID hospital data + JHU daily cases |
| **Decision tree** | Predicts the hospital risk level in 14 days → barrier measures | OWID + Kaggle *COVID-19 World Vaccination Progress* |
| **Agent** | Chains the 3 models: observe → listen → forecast → assess → decide | all of the above |

## How to run

Requirements: Python 3.10+ (no GPU needed). Trained models and processed data are already in `artifacts/` (~12 MB),
so the app runs without the raw data.

**1. Get the code**
```bash
git clone https://github.com/meriemsiad04/Project_17_Viral_Epidemics.git
cd Project_17_Viral_Epidemics
```

**2. Create a virtual environment (recommended)**
```bash
python -m venv .venv
```
- Windows: `.venv\Scripts\activate`
- macOS / Linux: `source .venv/bin/activate`

**3. Install the dependencies** (PyTorch is large, so this takes a few minutes)
```bash
pip install -r requirements.txt
```

**4. Launch the app**
```bash
streamlit run app.py
```
The app opens at http://localhost:8501.

**Demo tip:** open the **🤖 Agent** page, choose *Italy* and *2020-10-15*, then click **Lancer l'agent**.

| Page | Content |
|---|---|
| Accueil | Overview, architecture, data sources |
| Signaux web (Transformer) | Analyse any tweet, daily symptom signal, model evaluation |
| Alerte précoce | Web signal vs official cases, anomaly alerts, lead/lag analysis |
| Hospitalisations (LSTM) | 14-day hospital forecast for any country/date, comparison with baselines |
| Mesures barrières (Arbre) | Risk simulator, recommended measures, decision path, tree rules |
| Agent | Chains the three models and explains each step |

## Rebuild everything from raw data (optional)

The raw data (~260 MB) is not in the repository: the tweets file is larger than GitHub's 100 MB limit.

1. Get a Kaggle API token: kaggle.com → Settings → **Create New Token**, then put `kaggle.json` in
   `~/.kaggle/` (Windows: `C:\Users\<you>\.kaggle\`).
2. Download the data and retrain (~20 min on 4 CPU cores):
```bash
python scripts/download_data.py
python scripts/build_all.py
python scripts/build_all.py --only lstm tree   # or just some stages
```

Stages: `transformer` → `web` (daily signal + early warning) → `panel` (OWID + JHU + vaccination) → `lstm` → `tree`.

## Project layout

```
app.py                    Streamlit app (6 pages)
epidemic/
  config.py               paths, risk thresholds, settings
  lexicon.py              multilingual symptom lexicon (weak labels, 8 languages)
  text_transformer.py     BPE tokenizer + Transformer encoder (PyTorch), training, explanation
  web_signals.py          daily signal, JHU cases, lead/lag analysis, anomaly alerts
  epi_data.py             builds the country × day panel (OWID + JHU + vaccination)
  hospital_lstm.py        LSTM forecaster + baselines
  recommender.py          decision tree + barrier-measure catalogue
  agent.py                orchestration of the 3 models
scripts/
  download_data.py        fetches the 4 raw datasets
  build_all.py            trains models and writes artifacts/
artifacts/                trained models, metrics, processed data (used by the app)
```

## Method and results

### 1. Transformer: symptoms in tweets
- The tweets carry no symptom labels, so **weak supervision** is used: a multilingual lexicon (en, es, fr, it, de, pt, ja, zh)
  labels 5 classes: fever, respiratory, pneumonia/severe, general symptoms, symptom/case talk.
- A BPE tokenizer (16k sub-words) is trained on the corpus. The model is a 2-layer Transformer encoder (4 heads, d=128)
  trained from scratch.
- **Trigger dropout:** during training the lexicon keywords are deleted from 50% of examples, which forces the model to learn context.
- Results (held-out tweets):
  - macro-F1 **0.63** vs the lexicon labels
  - **72%** of symptom tweets still detected with every keyword removed (the lexicon gets 0% by construction)
  - 13% false positives on negative tweets
  - The "general symptoms" class is too rare to learn (12 test examples, F1 0.17)

### 2. Early warning: does the web lead official counts?
- The **share** of tweets with symptoms is used, not the count: the scraped volume jumps from 0 to 45k tweets/day for collection reasons.
- Alerts (rolling z-score ≥ 2) fire on **27–29 Jan 2020**, just after the Wuhan lockdown and before the early-February acceleration of world cases.
- Cross-correlation over the whole period is weak (best lag −1 day, r = 0.28): **no robust lead** shows up in this 7-week dataset. The app says so.

### 3. LSTM: hospitalisation curve
- One global model over 31 countries. Input: 28 days of log hospital load, log cases and their 7-day changes. Output: the next 14 days.
- Time split: training before Apr 2022, test from May 2022 onwards (7,319 windows the model never saw).

| Test (from May 2022) | MAE D+7 | MAE D+14 | median rel. error D+14 |
|---|---|---|---|
| **LSTM** | **10.3** | **19.7** | **17.1 %** |
| Persistence | 11.8 | 20.5 | 20.8 % |
| Linear trend | 20.2 | 40.8 | 20.2 % |

(MAE in hospitalised patients per million.)

### 4. Decision tree: barrier measures
- Target: hospital risk level **in 14 days** (Vigilance < 40 ≤ Modéré < 120 ≤ Élevé < 300 ≤ Critique, patients/million).
- Features: hospital load and its 7-day trend, ICU, cases and their trend, R, test positivity, % fully vaccinated, % aged 65+, hospital beds.
- Evaluated on **8 countries never seen** in training: accuracy **81.7%** (persistence baseline 75.0%), and **41%** of the 2,044 level changes anticipated (persistence: 0%).
- Each level maps to a bundle of measures, plus targeted rules (vaccination, testing, hospital capacity). The app shows the exact decision path.

### 5. Agent
The agent reads a country's state on a date, runs the Transformer on pasted tweets (or uses the archived Jan–Feb 2020 signal),
forecasts with the LSTM and gets the tree's risk level. It raises the level by one if the web signal alerts or the LSTM forecasts
more than +25%, then lists the measures.

## Limitations (worth stating in the report)
- The tweets cover only 10 Jan – 28 Feb 2020 and have no location. They cannot be joined with the hospital series (Mar 2020 – 2023),
  so web signal and hospital data are combined in the **agent**, not inside one model.
- Symptom labels are weak (lexicon-based); a hand-labelled test set would give a stronger evaluation.
- OWID hospital data = patients currently in hospital (occupancy), used as the "admissions curve".
- Educational decision-support tool; it does not replace public-health authorities.
