"""Filter the vaccination_search table (Global_vaccination_search_insights.csv) to U.S. rows and save it as vaccination_search_us.csv."""
import os
import pandas as pd

RAW = "/Users/ikenna/Documents/THESIS/outbreak-gnn-thesis/data/raw"
OUT = "/Users/ikenna/Documents/THESIS/outbreak-gnn-thesis/data/processed"
os.makedirs(OUT, exist_ok=True)

src = f"{RAW}/Global_vaccination_search_insights.csv"
dst = f"{OUT}/vaccination_search_us.csv"

total = kept = 0
for i, chunk in enumerate(pd.read_csv(src, dtype=str, chunksize=500_000)):
    us = chunk[chunk["country_region_code"] == "US"]
    us.to_csv(dst, mode="w" if i == 0 else "a", header=(i == 0), index=False)
    total += len(chunk)
    kept += len(us)
print(f"vaccination_search: {total:,} rows -> {kept:,} U.S. rows")
