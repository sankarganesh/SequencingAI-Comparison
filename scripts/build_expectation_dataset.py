"""
build_expectation_dataset.py - prepare the insurance customer expectation dataset.

Source : CoIL Challenge 2000 "The Insurance Company" benchmark, supplied by
         Sentient Machine Research (Amsterdam) and built on real business data
         from a Dutch insurer. Published by UCI.
         P. van der Putten and M. van Someren (eds), CoIL Challenge 2000:
         The Insurance Company Case, Sentient Machine Research, 2000.
         Licence: non-commercial research and education only.

Task   : predict whether a customer takes up a mobile home (caravan) policy -
         that is, whether the customer's expectation of the product converts
         into a purchase. 85 attributes per customer: sociodemographic data
         from the postcode area (1-43) and existing product ownership (44-85).

Training and evaluation files are combined, since targets are published for
both. The natural purchase rate is 5.97%, so a balanced sample is drawn and
the natural rate reported rather than hidden.

Writes data/expectation/expectationdata.csv. Standard library only.
"""

import csv
import io
import os
import random
import sys
import urllib.request
import zipfile

SOURCE_URL = ("https://archive.ics.uci.edu/static/public/125/"
              "insurance+company+benchmark+coil+2000.zip")
LOCAL_ZIP = "source_coil2000.zip"
OUTPUT_FILE = "data/expectation/expectationdata.csv"
SEED = 3131

# Attribute names from the dataset's own data dictionary, in file order
NAMES = """MOSTYPE MAANTHUI MGEMOMV MGEMLEEF MOSHOOFD MGODRK MGODPR MGODOV MGODGE
MRELGE MRELSA MRELOV MFALLEEN MFGEKIND MFWEKIND MOPLHOOG MOPLMIDD MOPLLAAG
MBERHOOG MBERZELF MBERBOER MBERMIDD MBERARBG MBERARBO MSKA MSKB1 MSKB2 MSKC
MSKD MHHUUR MHKOOP MAUT1 MAUT2 MAUT0 MZFONDS MZPART MINKM30 MINK3045 MINK4575
MINK7512 MINK123M MINKGEM MKOOPKLA PWAPART PWABEDR PWALAND PPERSAUT PBESAUT
PMOTSCO PVRAAUT PAANHANG PTRACTOR PWERKT PBROM PLEVEN PPERSONG PGEZONG PWAOREG
PBRAND PZEILPL PPLEZIER PFIETS PINBOED PBYSTAND AWAPART AWABEDR AWALAND
APERSAUT ABESAUT AMOTSCO AVRAAUT AAANHANG ATRACTOR AWERKT ABROM ALEVEN
APERSONG AGEZONG AWAOREG ABRAND AZEILPL APLEZIER AFIETS AINBOED ABYSTAND""".split()


def download():
    print("Downloading CoIL 2000 benchmark ...", flush=True)
    with urllib.request.urlopen(SOURCE_URL, timeout=300) as response, \
            open(LOCAL_ZIP, "wb") as handle:
        handle.write(response.read())


def read_rows(archive, name):
    with archive.open(name) as handle:
        text = io.TextIOWrapper(handle, encoding="latin-1")
        return [line.rstrip("\n").split("\t") for line in text if line.strip()]


def main():
    if not os.path.exists(LOCAL_ZIP):
        try:
            download()
        except Exception as error:
            print(f"Could not download the source: {error}")
            return 1

    with zipfile.ZipFile(LOCAL_ZIP) as archive:
        train = read_rows(archive, "ticdata2000.txt")
        evaluation = read_rows(archive, "ticeval2000.txt")
        targets = read_rows(archive, "tictgts2000.txt")

    print(f"Training rows   : {len(train)} ({len(train[0])} columns)")
    print(f"Evaluation rows : {len(evaluation)} (+{len(targets)} published targets)")

    records = []
    for row in train:
        if len(row) == len(NAMES) + 1:
            records.append((row[:len(NAMES)], float(row[-1])))
    for row, target in zip(evaluation, targets):
        if len(row) == len(NAMES):
            records.append((row, float(target[0])))

    usable, skipped = [], 0
    for features, label in records:
        try:
            usable.append(([float(v) for v in features], 1.0 if label >= 1 else 0.0))
        except ValueError:
            skipped += 1

    positives = [r for r in usable if r[1] == 1.0]
    negatives = [r for r in usable if r[1] == 0.0]
    total = len(usable)
    print(f"\nUsable customers: {total} ({skipped} skipped)")
    print(f"Natural purchase rate: {len(positives)} of {total} "
          f"= {100*len(positives)/total:.2f}%")

    random.seed(SEED)
    take = min(len(positives), len(negatives))
    sample = positives + random.sample(negatives, take)
    random.shuffle(sample)

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["CustomerId"] + NAMES + ["PolicyTakeUp"])
        for index, (features, label) in enumerate(sample, start=1):
            writer.writerow([index] + features + [label])

    print(f"\nWrote {OUTPUT_FILE}: {len(sample)} customers "
          f"({len(positives)} take-ups, {take} not), {len(NAMES)} features")
    return 0


if __name__ == "__main__":
    sys.exit(main())
