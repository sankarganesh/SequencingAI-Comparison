"""
build_insurance_dataset.py - prepare the insurance agent-communication dataset.

Source : avis-assurance.fr customer reviews of French insurers, published at
         github.com/mlouward/insurance-reviews-nlp (avisassurance_train.csv).
         Real reviews, real insurers, customer-given ratings of 1 to 5.

Two filters are applied, both stated rules rather than judgement calls:
  1. the review must mention an agent, adviser, broker or an act of
     communication, since the study is about agent miscommunication;
  2. a balanced sample is drawn across the five rating levels, so the
     classification metrics are not decided by class imbalance.

Writes data/insurance_reviews.csv (review_text, rating, insurer, product).
Standard library only.
"""

import csv
import random
import re
import sys
import urllib.request

SOURCE_URL = ("https://raw.githubusercontent.com/mlouward/"
              "insurance-reviews-nlp/master/avisassurance_train.csv")
OUTPUT_FILE = "data/agentcomm/insurance_reviews.csv"
PER_RATING = 400          # balanced sample: 400 reviews per star level
SEED = 1947

# Agent, adviser and communication vocabulary used to select relevant reviews
COMMUNICATION = re.compile(
    r"(conseill|agent|courtier|interlocut|expliqu|explication|information|"
    r"renseign|accueil|réponse|répond|repond|contact|téléphon|telephon|"
    r"commercial|vendeur|souscription|devis|écoute|ecoute|joindre|joignable)",
    re.IGNORECASE)


def download(path):
    print("Downloading source reviews ...", flush=True)
    request = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "algo-study/1.0"})
    with urllib.request.urlopen(request, timeout=300) as response, \
            open(path, "wb") as handle:
        handle.write(response.read())


def clean(text):
    return " ".join(str(text or "").replace('"', "'").split())


def main():
    local = "source_reviews.csv"
    try:
        open(local, encoding="utf-8").close()
    except OSError:
        try:
            download(local)
        except Exception as error:
            print(f"Could not download the source: {error}")
            return 1

    csv.field_size_limit(10 ** 7)
    with open(local, encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle, delimiter=";")
                if r.get("avis") and r.get("note")]
    print(f"Source reviews: {len(rows)}")

    relevant = [r for r in rows if COMMUNICATION.search(r["avis"])]
    print(f"Mentioning an agent or an act of communication: {len(relevant)}")

    by_rating = {}
    for row in relevant:
        text = clean(row["avis"])
        if len(text) < 30:
            continue
        try:
            rating = int(float(row["note"]))
        except ValueError:
            continue
        if 1 <= rating <= 5:
            by_rating.setdefault(rating, []).append(
                [text, rating, clean(row.get("assureur")), clean(row.get("produit"))])

    random.seed(SEED)
    sample = []
    for rating in sorted(by_rating):
        pool = by_rating[rating]
        take = min(PER_RATING, len(pool))
        sample.extend(random.sample(pool, take))
        print(f"  rating {rating}: {len(pool)} available, {take} taken")

    random.shuffle(sample)

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["review_text", "rating", "insurer", "product"])
        writer.writerows(sample)

    print(f"\nWrote {OUTPUT_FILE} with {len(sample)} reviews "
          f"from {len(set(r[2] for r in sample))} insurers.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
