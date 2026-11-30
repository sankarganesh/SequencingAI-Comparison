"""
build_complaints_dataset.py - prepare the claim settlement complaints dataset.

Source : Consumer Financial Protection Bureau (CFPB) Consumer Complaint
         Database, public API, free and without a key.
         https://www.consumerfinance.gov/data-research/consumer-complaints/

Task   : predict whether a complaint ended in relief for the consumer.
         company_response of "Closed with monetary relief" or "Closed with
         non-monetary relief" counts as relief; "Closed with explanation" and
         the rest do not.

Only fields known from the complaint itself are used as features. The "timely"
flag is deliberately excluded: it is recorded at the same moment as the
outcome, so feeding it in would leak the answer.

Writes data/settlement/complaintsdata.csv. Standard library only.
"""

import csv
import json
import random
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime

API = "https://www.consumerfinance.gov/data-research/consumer-complaints/search/api/v1/"
PAGE_SIZE = 500
TARGET_PER_CLASS = 1500
OUTPUT_FILE = "data/settlement/complaintsdata.csv"
SEED = 7788

RELIEF_RESPONSES = {"Closed with monetary relief", "Closed with non-monetary relief"}


def fetch(offset, size):
    query = urllib.parse.urlencode({
        "size": size,
        "frm": offset,
        "no_aggs": "true",
        "date_received_min": "2023-01-01",
    })
    # Note: this API rejects custom User-Agent strings with HTTP 403, so the
    # default urllib header is used deliberately.
    with urllib.request.urlopen(f"{API}?{query}", timeout=90) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return [h["_source"] for h in payload.get("hits", {}).get("hits", [])]


def days_between(start, end):
    try:
        a = datetime.fromisoformat(start.replace("Z", "+00:00"))
        b = datetime.fromisoformat(end.replace("Z", "+00:00"))
        return max(0, (b - a).days)
    except Exception:
        return None


def main():
    print("Fetching CFPB complaints ...", flush=True)
    raw = []
    for offset in range(0, 10000, PAGE_SIZE):
        batch = None
        for attempt in range(4):
            try:
                batch = fetch(offset, PAGE_SIZE)
                break
            except Exception as error:
                print(f"  offset {offset} attempt {attempt+1}: {error}", flush=True)
                time.sleep(20 * (attempt + 1))   # back off; the API throttles bursts
        if batch is None:
            break
        if not batch:
            break
        raw.extend(batch)
        print(f"  fetched {len(raw)}", flush=True)
        time.sleep(1)   # brief pause between pages
        if len(raw) >= 10000:
            break

    if not raw:
        print("No complaints returned.")
        return 1

    responses = Counter(r.get("company_response") for r in raw)
    print("\ncompany_response spread:")
    for key, count in responses.most_common():
        print(f"   {str(key):40} {count}")

    # Rank-encode the high-cardinality text fields by how often they occur
    def rank_map(field):
        counts = Counter((r.get(field) or "Unknown") for r in raw)
        return {value: rank for rank, (value, _) in enumerate(counts.most_common())}

    product_rank = rank_map("product")
    issue_rank = rank_map("issue")
    state_rank = rank_map("state")
    channel_rank = rank_map("submitted_via")
    company_volume = Counter((r.get("company") or "Unknown") for r in raw)

    relief, no_relief = [], []
    for record in raw:
        response = record.get("company_response")
        if response is None:
            continue
        gap = days_between(record.get("date_received", ""),
                           record.get("date_sent_to_company", ""))
        if gap is None:
            continue

        try:
            month = datetime.fromisoformat(
                record["date_received"].replace("Z", "+00:00")).month
        except Exception:
            continue

        row = [
            record.get("complaint_id", "complaint"),
            product_rank.get(record.get("product") or "Unknown", 0),
            issue_rank.get(record.get("issue") or "Unknown", 0),
            state_rank.get(record.get("state") or "Unknown", 0),
            channel_rank.get(record.get("submitted_via") or "Unknown", 0),
            gap,
            month,
            company_volume[(record.get("company") or "Unknown")],
            1 if record.get("sub_issue") else 0,
            1 if record.get("tags") else 0,
        ]
        label = 1.0 if response in RELIEF_RESPONSES else 0.0
        row.append(label)
        (relief if label == 1.0 else no_relief).append(row)

    total = len(relief) + len(no_relief)
    print(f"\nUsable complaints: {total}")
    print(f"Natural relief rate: {len(relief)} of {total} = {100*len(relief)/total:.2f}%")

    random.seed(SEED)
    take = min(TARGET_PER_CLASS, len(relief), len(no_relief))
    if take == 0:
        print("One class is empty; cannot build a balanced set.")
        return 1
    sample = random.sample(relief, take) + random.sample(no_relief, take)
    random.shuffle(sample)

    header = ["ComplaintId", "ProductRank", "IssueRank", "StateRank", "ChannelRank",
              "DaysToCompany", "MonthReceived", "CompanyVolume", "HasSubIssue",
              "HasTags", "ReliefGiven"]
    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(sample)

    print(f"\nWrote {OUTPUT_FILE}: {len(sample)} complaints "
          f"({take} with relief, {take} without), {len(header)-2} features")
    return 0


if __name__ == "__main__":
    sys.exit(main())
