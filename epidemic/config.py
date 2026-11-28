"""Central configuration: paths, constants and shared settings."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
ART_DIR = ROOT / "artifacts"

# ---- Raw files (see scripts/download_data.py) --------------------------------
TWEETS_CSV = RAW_DIR / "covid_19_tweets.csv"            # Kaggle: tariqsays/covid-19-tweets-dataset
VACC_CSV = RAW_DIR / "country_vaccinations.csv"         # Kaggle: gpreda/covid-world-vaccination-progress
OWID_CSV = RAW_DIR / "owid-covid-data.csv"              # Our World in Data (hospital data)
JHU_CSV = RAW_DIR / "jhu_confirmed_global.csv"          # JHU CSSE daily confirmed cases

# ---- Generated artifacts (built by scripts/build_all.py) ---------------------
TRANSFORMER_DIR = ART_DIR / "transformer"
LSTM_DIR = ART_DIR / "lstm"
TREE_DIR = ART_DIR / "tree"
WEB_DAILY = ART_DIR / "web_daily_signal.csv"
TWEET_SAMPLES = ART_DIR / "tweet_samples.csv"
JHU_DAILY = ART_DIR / "jhu_daily_cases.csv"
EPI_PANEL = ART_DIR / "epi_panel.csv.gz"                # OWID + vaccination, selected countries
EARLY_WARNING = ART_DIR / "early_warning.json"

SEED = 42

# Hospital pressure levels (patients in hospital per million inhabitants).
# Roughly the 25th / 75th / 90th percentiles of all OWID country-days.
RISK_THRESHOLDS = [40.0, 120.0, 300.0]
RISK_LABELS = ["Vigilance", "Modéré", "Élevé", "Critique"]
RISK_COLORS = ["#2e9e5b", "#e0b100", "#e8731a", "#c62828"]

# LSTM settings
LSTM_INPUT_DAYS = 28
LSTM_HORIZON = 14
LSTM_TRAIN_END = "2022-04-01"     # windows whose target ends before this -> train
LSTM_TEST_START = "2022-05-01"    # windows whose input starts after this -> test

# Decision tree: predict the risk level this many days ahead
TREE_LEAD_DAYS = 14

# Countries kept in the epidemiological panel (need long daily hospital series)
MIN_HOSP_DAYS = 600


def risk_level(hosp_per_million: float) -> int:
    """Map a hospital load (patients / million) to a risk level 0..3."""
    lvl = 0
    for t in RISK_THRESHOLDS:
        if hosp_per_million >= t:
            lvl += 1
    return lvl
