"""Download the four raw datasets into data/raw/.

Kaggle datasets need the Kaggle API (``pip install kaggle``) and a token in
~/.kaggle/kaggle.json (Kaggle → Settings → Create New Token). You can also
download them by hand from the URLs below and unzip them into data/raw/.
"""
from __future__ import annotations

import subprocess
import sys
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"

KAGGLE = {
    # https://www.kaggle.com/datasets/tariqsays/covid-19-tweets-dataset
    "tariqsays/covid-19-tweets-dataset": "covid_19_tweets.csv",
    # https://www.kaggle.com/datasets/gpreda/covid-world-vaccination-progress
    "gpreda/covid-world-vaccination-progress": "country_vaccinations.csv",
}
HTTP = {
    "owid-covid-data.csv":
        "https://raw.githubusercontent.com/owid/covid-19-data/master/public/data/owid-covid-data.csv",
    "jhu_confirmed_global.csv":
        "https://raw.githubusercontent.com/CSSEGISandData/COVID-19/master/csse_covid_19_data/"
        "csse_covid_19_time_series/time_series_covid19_confirmed_global.csv",
}


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for ref, fname in KAGGLE.items():
        if (RAW / fname).exists():
            print(f"✓ {fname}")
            continue
        print(f"↓ Kaggle {ref}")
        cmd = ["kaggle", "datasets", "download", "-d", ref, "-f", fname, "-p", str(RAW), "--unzip"]
        if subprocess.call(cmd) != 0:
            sys.exit(f"Kaggle download failed for {ref}. Download {fname} manually into {RAW}.")
    for fname, url in HTTP.items():
        if (RAW / fname).exists():
            print(f"✓ {fname}")
            continue
        print(f"↓ {url}")
        urllib.request.urlretrieve(url, RAW / fname)
    print("All raw data ready in", RAW)


if __name__ == "__main__":
    main()
