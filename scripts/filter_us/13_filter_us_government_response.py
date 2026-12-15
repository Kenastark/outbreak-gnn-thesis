"""Filter the government_response table (oxford-government-response.csv) to U.S. rows and save it as government_response_us.csv."""
import os
import pandas as pd

RAW = "/Users/ikenna/Documents/THESIS/outbreak-gnn-thesis/data/raw"
OUT = "/Users/ikenna/Documents/THESIS/outbreak-gnn-thesis/data/processed"
os.makedirs(OUT, exist_ok=True)

src = f"{RAW}/oxford-government-response.csv"
dst = f"{OUT}/government_response_us.csv"

total = kept = 0
for i, chunk in enumerate(pd.read_csv(src, dtype=str, chunksize=500_000)):
    us = chunk[chunk["location_key"].str.match(r"^US(_|$)", na=False)]
    us.to_csv(dst, mode="w" if i == 0 else "a", header=(i == 0), index=False)
    total += len(chunk)
    kept += len(us)
print(f"government_response: {total:,} rows -> {kept:,} U.S. rows")
