"""
fetch_aqi.py - build aqidata.csv from live air-quality readings.

Source : Open-Meteo Air Quality API (https://open-meteo.com/en/docs/air-quality-api)
         Free, no API key, CC-BY 4.0. Built on Copernicus CAMS model output.
Why not OpenAQ: the v2 endpoint used by the earlier script is permanently
         retired (HTTP 410) and v3 requires a registered API key.

Writes CityName,AQI,PM25,PM10,RecordDate - the schema DataLoader expects.
Uses only the Python standard library, so no pip install is needed.

Usage: python3 fetch_aqi.py
"""

import csv
import json
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone

API = "https://air-quality-api.open-meteo.com/v1/air-quality"

# 20 Indian cities and 10 from elsewhere, with their coordinates
CITIES = [
    ("Delhi", 28.61, 77.21), ("Mumbai", 19.08, 72.88),
    ("Bangalore", 12.97, 77.59), ("Hyderabad", 17.39, 78.49),
    ("Kolkata", 22.57, 88.36), ("Chennai", 13.08, 80.27),
    ("Pune", 18.52, 73.86), ("Ahmedabad", 23.02, 72.57),
    ("Jaipur", 26.91, 75.79), ("Lucknow", 26.85, 80.95),
    ("Surat", 21.17, 72.83), ("Chandigarh", 30.73, 76.78),
    ("Indore", 22.72, 75.86), ("Nagpur", 21.15, 79.09),
    ("Vadodara", 22.31, 73.18), ("Ghaziabad", 28.67, 77.45),
    ("Noida", 28.54, 77.39), ("Thane", 19.22, 72.98),
    ("Visakhapatnam", 17.69, 83.22), ("Bhopal", 23.26, 77.41),
    ("NewYork", 40.71, -74.01), ("London", 51.51, -0.13),
    ("Tokyo", 35.68, 139.69), ("Beijing", 39.90, 116.41),
    ("Shanghai", 31.23, 121.47), ("Singapore", 1.35, 103.82),
    ("Seoul", 37.57, 126.98), ("Bangkok", 13.76, 100.50),
    ("Dubai", 25.20, 55.27), ("Toronto", 43.65, -79.38),
]

OUTPUT_FILE = "data/aqi/aqidata.csv"


def fetch():
    """One request for all cities, as the API accepts coordinate lists."""
    query = urllib.parse.urlencode({
        "latitude": ",".join(str(c[1]) for c in CITIES),
        "longitude": ",".join(str(c[2]) for c in CITIES),
        "current": "us_aqi,pm2_5,pm10",
        "timezone": "UTC",
    })
    url = f"{API}?{query}"
    print(f"Requesting {len(CITIES)} cities from Open-Meteo ...")

    request = urllib.request.Request(url, headers={"User-Agent": "aqi-study/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}")
        payload = json.loads(response.read().decode("utf-8"))

    # A single coordinate returns an object; several return a list
    return payload if isinstance(payload, list) else [payload]


def main():
    try:
        results = fetch()
    except Exception as error:
        print(f"Could not reach the API: {error}")
        print("aqidata.csv has been left untouched.")
        return 1

    if len(results) != len(CITIES):
        print(f"Expected {len(CITIES)} results, received {len(results)}.")
        return 1

    rows, skipped = [], []
    for (name, _lat, _lon), result in zip(CITIES, results):
        current = result.get("current", {})
        aqi, pm25, pm10 = current.get("us_aqi"), current.get("pm2_5"), current.get("pm10")

        if aqi is None:
            skipped.append(name)
            continue

        stamp = current.get("time", datetime.now(timezone.utc).isoformat())
        rows.append([name, int(round(aqi)), pm25, pm10, f"{stamp}+00:00"])

    if not rows:
        print("No usable readings returned; aqidata.csv left untouched.")
        return 1

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["CityName", "AQI", "PM25", "PM10", "RecordDate"])
        writer.writerows(rows)

    values = [r[1] for r in rows]
    print(f"Wrote {OUTPUT_FILE} with {len(rows)} records.")
    print(f"AQI range {min(values)} to {max(values)}, mean {sum(values)/len(values):.2f}")
    if skipped:
        print(f"No reading for: {', '.join(skipped)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
