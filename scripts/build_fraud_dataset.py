"""
build_fraud_dataset.py - prepare the insurance fraud detection dataset.

Source : the automobile insurance fraud dataset (carclaims), 15,420 real motor
         claims with 33 attributes and an audited FraudFound label. Long used
         as a benchmark in the fraud detection literature. Obtained from
         github.com/Rashmi-77/Vehicle-Insurance-Fraud-Detection.

The raw file is mostly categorical, with several columns holding ranges rather
than numbers ("20,000 to 29,000", "more than 7"). Those are mapped onto an
ordered scale that preserves their natural ordering; genuine yes/no columns
become 0/1. Nothing is invented: every feature comes from a recorded field.

Class balance: fraud is 5.99% of the raw file. A balanced sample is drawn
(every fraud case plus an equal number of legitimate claims) so that the
classification metrics measure detection rather than the base rate. The natural
rate is reported so the imbalance is not hidden.

Writes data/fraud/frauddata.csv. Standard library only.
"""

import csv
import random
import sys
import urllib.request

SOURCE_URL = ("https://raw.githubusercontent.com/Rashmi-77/"
              "Vehicle-Insurance-Fraud-Detection/main/carclaims.csv")
LOCAL_SOURCE = "source_carclaims.csv"
OUTPUT_FILE = "data/fraud/frauddata.csv"
SEED = 2024

# Ordered scales for the range-valued columns
ORDINAL = {
    "VehiclePrice": ["less than 20,000", "20,000 to 29,000", "30,000 to 39,000",
                     "40,000 to 59,000", "60,000 to 69,000", "more than 69,000"],
    "Days:Policy-Accident": ["none", "1 to 7", "8 to 15", "15 to 30", "more than 30"],
    "Days:Policy-Claim": ["none", "8 to 15", "15 to 30", "more than 30"],
    "PastNumberOfClaims": ["none", "1", "2 to 4", "more than 4"],
    "AgeOfVehicle": ["new", "2 years", "3 years", "4 years", "5 years",
                     "6 years", "7 years", "more than 7"],
    "AgeOfPolicyHolder": ["16 to 17", "18 to 20", "21 to 25", "26 to 30", "31 to 35",
                          "36 to 40", "41 to 50", "51 to 65", "over 65"],
    "NumberOfSuppliments": ["none", "1 to 2", "3 to 5", "more than 5"],
    "AddressChange-Claim": ["no change", "4 to 8 years", "2 to 3 years",
                            "1 year", "under 6 months"],
    "NumberOfCars": ["1 vehicle", "2 vehicles", "3 to 4", "5 to 8", "more than 8"],
}

# Yes/no and two-value columns, with the value that maps to 1
BINARY = {
    "AccidentArea": "Urban",
    "Sex": "Male",
    "Fault": "Policy Holder",
    "PoliceReportFiled": "Yes",
    "WitnessPresent": "Yes",
    "AgentType": "External",
}

NUMERIC = ["Age", "Deductible", "DriverRating", "WeekOfMonth", "WeekOfMonthClaimed"]

FEATURE_ORDER = (NUMERIC
                 + sorted(ORDINAL)
                 + sorted(BINARY)
                 + ["BasePolicyCollision", "BasePolicyLiability"])


def download():
    print("Downloading source claims ...", flush=True)
    request = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "algo-study/1.0"})
    with urllib.request.urlopen(request, timeout=300) as response, \
            open(LOCAL_SOURCE, "wb") as handle:
        handle.write(response.read())


def encode(row):
    values = []
    for column in NUMERIC:
        try:
            values.append(float(row[column]))
        except (TypeError, ValueError):
            return None
    for column in sorted(ORDINAL):
        scale = ORDINAL[column]
        value = (row.get(column) or "").strip()
        if value not in scale:
            return None
        values.append(float(scale.index(value)))
    for column in sorted(BINARY):
        values.append(1.0 if (row.get(column) or "").strip() == BINARY[column] else 0.0)

    base = (row.get("BasePolicy") or "").strip()
    values.append(1.0 if base == "Collision" else 0.0)
    values.append(1.0 if base == "Liability" else 0.0)
    return values


def main():
    try:
        open(LOCAL_SOURCE, encoding="utf-8").close()
    except OSError:
        try:
            download()
        except Exception as error:
            print(f"Could not download the source: {error}")
            return 1

    with open(LOCAL_SOURCE, encoding="utf-8", errors="replace") as handle:
        rows = list(csv.DictReader(handle))
    print(f"Source claims: {len(rows)}")

    fraud, legitimate, unusable = [], [], 0
    for row in rows:
        features = encode(row)
        if features is None:
            unusable += 1
            continue
        label = 1.0 if (row.get("FraudFound") or "").strip() == "Yes" else 0.0
        (fraud if label == 1.0 else legitimate).append(
            [row.get("PolicyNumber", "claim")] + features + [label])

    total = len(fraud) + len(legitimate)
    print(f"Usable claims: {total} ({unusable} dropped for unmapped values)")
    print(f"Natural fraud rate: {len(fraud)} of {total} = {100*len(fraud)/total:.2f}%")

    random.seed(SEED)
    sample = fraud + random.sample(legitimate, min(len(fraud), len(legitimate)))
    random.shuffle(sample)

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["PolicyNumber"] + FEATURE_ORDER + ["FraudFound"])
        writer.writerows(sample)

    print(f"\nWrote {OUTPUT_FILE}: {len(sample)} claims "
          f"({len(fraud)} fraud, {len(sample)-len(fraud)} legitimate), "
          f"{len(FEATURE_ORDER)} features")
    return 0


if __name__ == "__main__":
    sys.exit(main())
