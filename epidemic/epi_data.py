"""Build the daily epidemiological panel used by the LSTM and the decision tree.

Sources merged per country and day:
- OWID: hospital & ICU occupancy, reproduction rate, positivity, demographics
- JHU CSSE: daily confirmed cases (OWID's final release only has weekly cases)
- Kaggle "COVID-19 World Vaccination Progress": % fully vaccinated
"""
from __future__ import annotations

import pandas as pd

from .config import EPI_PANEL, JHU_CSV, MIN_HOSP_DAYS, OWID_CSV, VACC_CSV

JHU_TO_OWID = {"US": "United States", "Korea, South": "South Korea", "Taiwan*": "Taiwan"}

OWID_COLS = [
    "iso_code", "location", "continent", "date", "hosp_patients_per_million", "icu_patients_per_million",
    "reproduction_rate", "positive_rate", "stringency_index", "aged_65_older",
    "hospital_beds_per_thousand", "population",
]


def _jhu_daily_by_country(path=JHU_CSV) -> pd.DataFrame:
    raw = pd.read_csv(path)
    raw["Country/Region"] = raw["Country/Region"].replace(JHU_TO_OWID)
    cum = raw.groupby("Country/Region")[raw.columns[4:]].sum().T
    cum.index = pd.to_datetime(cum.index, format="%m/%d/%y")
    new = cum.diff().clip(lower=0)
    smooth = new.rolling(7, min_periods=1).mean()
    out = smooth.stack().rename("new_cases_7d").reset_index()
    out.columns = ["date", "location", "new_cases_7d"]
    return out


def build_panel(save: bool = True) -> pd.DataFrame:
    owid = pd.read_csv(OWID_CSV, usecols=OWID_COLS, parse_dates=["date"], low_memory=False)
    owid = owid[~owid["iso_code"].str.startswith("OWID_", na=True)]
    counts = owid.dropna(subset=["hosp_patients_per_million"]).groupby("location").size()
    keep = counts[counts >= MIN_HOSP_DAYS].index
    owid = owid[owid["location"].isin(keep)]

    jhu = _jhu_daily_by_country()
    df = owid.merge(jhu, on=["date", "location"], how="inner")
    df["cases_per_million"] = df["new_cases_7d"] / df["population"] * 1e6

    vacc = pd.read_csv(VACC_CSV, usecols=["iso_code", "date", "people_fully_vaccinated_per_hundred"],
                       parse_dates=["date"])
    df = df.merge(vacc, on=["iso_code", "date"], how="left")

    parts = []
    for loc, g in df.sort_values("date").groupby("location"):
        g = g.set_index("date").asfreq("D")
        g[["iso_code", "location", "continent"]] = g[["iso_code", "location", "continent"]].ffill().bfill()
        num = ["hosp_patients_per_million", "icu_patients_per_million", "cases_per_million",
               "reproduction_rate", "positive_rate", "stringency_index"]
        g[num] = g[num].interpolate(limit=7, limit_area="inside")
        v = g["people_fully_vaccinated_per_hundred"].interpolate(limit_area="inside").ffill()
        v[g.index < "2020-12-01"] = 0.0
        g["fully_vaccinated_pct"] = v.fillna(0.0)
        g[["aged_65_older", "hospital_beds_per_thousand", "population"]] = \
            g[["aged_65_older", "hospital_beds_per_thousand", "population"]].ffill().bfill()
        parts.append(g.drop(columns=["people_fully_vaccinated_per_hundred", "new_cases_7d"]).reset_index())
    panel = pd.concat(parts, ignore_index=True)
    panel = panel.dropna(subset=["hosp_patients_per_million"], how="all")
    panel = panel.rename(columns={"hosp_patients_per_million": "hosp_pm", "icu_patients_per_million": "icu_pm",
                                  "cases_per_million": "cases_pm"})
    if save:
        EPI_PANEL.parent.mkdir(parents=True, exist_ok=True)
        panel.to_csv(EPI_PANEL, index=False, compression="gzip")
    return panel


def load_panel() -> pd.DataFrame:
    return pd.read_csv(EPI_PANEL, parse_dates=["date"])
