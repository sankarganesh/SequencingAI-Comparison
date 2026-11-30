"""
fetch_financial.py - build financialdata.csv from real World Bank data.

Source : World Bank Open Data API (https://api.worldbank.org/v2), which serves
         the Global Findex database alongside the World Development Indicators.
         Free, no API key, CC-BY 4.0.

Task   : predict financial inclusion (account ownership, % of adults 15+) from
         six development and banking-infrastructure indicators.

Target  FX.OWN.TOTL.ZS     Account ownership (% age 15+)           [Findex]
Feature FB.ATM.TOTL.P5     ATMs per 100,000 adults
Feature FB.CBK.BRCH.P5     Bank branches per 100,000 adults
Feature NY.GDP.PCAP.CD     GDP per capita (current US$)
Feature IT.CEL.SETS.P2     Mobile subscriptions per 100 people
Feature IT.NET.USER.ZS     Individuals using the internet (%)
Feature SP.URB.TOTL.IN.ZS  Urban population (%)

Standard library only - nothing to install.
Usage: python3 fetch_financial.py
"""

import csv
import json
import sys
import urllib.request

API = "https://api.worldbank.org/v2/country/all/indicator/{}?format=json&per_page=400&mrnev=1"

TARGET = ("FX.OWN.TOTL.ZS", "AccountOwnership")
FEATURES = [
    ("FB.ATM.TOTL.P5", "ATMsPer100k"),
    ("FB.CBK.BRCH.P5", "BranchesPer100k"),
    ("NY.GDP.PCAP.CD", "GDPPerCapita"),
    ("IT.CEL.SETS.P2", "MobileSubsPer100"),
    ("IT.NET.USER.ZS", "InternetUsersPct"),
    ("SP.URB.TOTL.IN.ZS", "UrbanPopPct"),
]

OUTPUT_FILE = "data/financial/financialdata.csv"

# World Bank mixes regional aggregates into "all countries"; these are not nations
AGGREGATE_CODES = {
    "WLD", "EAS", "ECS", "LCN", "MEA", "NAC", "SAS", "SSF", "EUU", "ARB", "CEB",
    "EAR", "EAP", "TEA", "ECA", "TEC", "FCS", "HPC", "HIC", "IBD", "IBT", "IDB",
    "IDX", "IDA", "LTE", "LCA", "LDC", "LMY", "LIC", "LMC", "MIC", "MNA", "TMN",
    "OED", "OSS", "PSS", "PST", "PRE", "SST", "TSA", "SSA", "TSS", "UMC", "AFE",
    "AFW", "CSS", "EMU", "INX", "NAF", "TLA",
}


def fetch_indicator(code):
    """Return {iso3: value} for the most recent non-empty year per country."""
    url = API.format(code)
    request = urllib.request.Request(url, headers={"User-Agent": "algo-study/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = json.loads(response.read().decode("utf-8"))

    if not isinstance(payload, list) or len(payload) < 2 or payload[1] is None:
        raise RuntimeError(f"No data returned for {code}")

    values = {}
    for row in payload[1]:
        iso3 = row.get("countryiso3code")
        value = row.get("value")
        if iso3 and value is not None and iso3 not in AGGREGATE_CODES:
            values[iso3] = (row["country"]["value"], float(value), row.get("date"))
    return values


def main():
    print("Fetching World Bank indicators ...")
    try:
        target_values = fetch_indicator(TARGET[0])
        print(f"  {TARGET[1]:18} {len(target_values)} countries")

        feature_values = {}
        for code, label in FEATURES:
            feature_values[code] = fetch_indicator(code)
            print(f"  {label:18} {len(feature_values[code])} countries")
    except Exception as error:
        print(f"Could not reach the API: {error}")
        return 1

    # Keep only countries holding every indicator, so no imputation is needed
    rows, dropped = [], 0
    for iso3, (name, target, year) in sorted(target_values.items()):
        features = []
        complete = True
        for code, _label in FEATURES:
            entry = feature_values[code].get(iso3)
            if entry is None:
                complete = False
                break
            features.append(round(entry[1], 4))

        if not complete:
            dropped += 1
            continue

        rows.append([name.replace(",", ""), iso3, round(target, 4)] + features + [year])

    if not rows:
        print("No country held every indicator; nothing written.")
        return 1

    header = ["CountryName", "ISO3", TARGET[1]] + [label for _c, label in FEATURES] + ["TargetYear"]
    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)

    targets = [r[2] for r in rows]
    print(f"\nWrote {OUTPUT_FILE} with {len(rows)} countries "
          f"({dropped} dropped for missing indicators).")
    print(f"{TARGET[1]} range {min(targets):.2f} to {max(targets):.2f}, "
          f"mean {sum(targets)/len(targets):.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
