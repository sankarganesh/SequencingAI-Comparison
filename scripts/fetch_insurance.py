"""
fetch_insurance.py - build a real insurance review dataset.

Source : Trustpilot reviews published on the Hugging Face Hub as
         Kerassy/trustpilot-reviews-123k, read through the public
         datasets-server API. Free, no API key.

Rows are kept only where the Trustpilot category is "Money & Insurance",
so the text really is customers writing about insurance and financial
service providers. Each row carries the review text and its 1-5 star rating.

Writes data/insurance_reviews.csv with columns:
    review_text, review_title, rating, company
Standard library only.
"""

import csv
import json
import sys
import time
import urllib.parse
import urllib.request

DATASET = "Kerassy/trustpilot-reviews-123k"
BASE = "https://datasets-server.huggingface.co/rows"
CATEGORY = "Money & Insurance"
PAGE_SIZE = 100
MAX_PAGES = 400
TARGET_ROWS = 1200
OUTPUT_FILE = "data/agentcomm/insurance_reviews_trustpilot.csv"


def fetch_page(offset):
    query = urllib.parse.urlencode({
        "dataset": DATASET,
        "config": "default",
        "split": "train",
        "offset": offset,
        "length": PAGE_SIZE,
    })
    request = urllib.request.Request(f"{BASE}?{query}",
                                     headers={"User-Agent": "algo-study/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def clean(text):
    """Flatten a review to a single CSV-safe line."""
    if not text:
        return ""
    return " ".join(str(text).replace('"', "'").split())


def main():
    collected = []
    seen_categories = set()
    offset = 0
    pages = 0

    print(f"Scanning {DATASET} for category '{CATEGORY}' ...", flush=True)

    while pages < MAX_PAGES and len(collected) < TARGET_ROWS:
        try:
            payload = fetch_page(offset)
        except Exception as error:
            print(f"  request failed at offset {offset}: {error}")
            time.sleep(2)
            offset += PAGE_SIZE
            pages += 1
            continue

        rows = payload.get("rows", [])
        if not rows:
            break

        for entry in rows:
            row = entry.get("row", {})
            seen_categories.add(row.get("category"))
            if row.get("category") != CATEGORY:
                continue

            review = clean(row.get("review"))
            stars = row.get("stars")
            if not review or len(review) < 20 or stars is None:
                continue

            collected.append([
                review,
                clean(row.get("title")),
                int(stars),
                clean(row.get("company")),
            ])

        offset += PAGE_SIZE
        pages += 1
        if pages % 25 == 0:
            print(f"  scanned {offset} rows, kept {len(collected)}", flush=True)

    if not collected:
        print("No matching rows found. Categories seen:")
        for category in sorted(c for c in seen_categories if c):
            print("   ", category)
        return 1

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["review_text", "review_title", "rating", "company"])
        writer.writerows(collected)

    ratings = [r[2] for r in collected]
    spread = {s: ratings.count(s) for s in sorted(set(ratings))}
    print(f"\nWrote {OUTPUT_FILE} with {len(collected)} reviews "
          f"from {len(set(r[3] for r in collected))} companies.")
    print(f"Rating spread: {spread}")
    print(f"Mean rating: {sum(ratings)/len(ratings):.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
