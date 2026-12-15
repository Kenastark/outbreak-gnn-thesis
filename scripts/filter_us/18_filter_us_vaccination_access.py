"""Filter the vaccination_access table (facility-boundary-us-all.csv) to U.S. rows and save it as vaccination_access_us.csv."""
import os
import pandas as pd

RAW = "/Users/ikenna/Documents/THESIS/outbreak-gnn-thesis/data/raw"
OUT = "/Users/ikenna/Documents/THESIS/outbreak-gnn-thesis/data/processed"
os.makedirs(OUT, exist_ok=True)

src = f"{RAW}/facility-boundary-us-all.csv"
dst = f"{OUT}/vaccination_access_us.csv"

total = kept = 0
for i, chunk in enumerate(pd.read_csv(src, dtype=str, chunksize=100_000)):
    us = chunk[chunk["facility_country_region_code"] == "US"]
    us.to_csv(dst, mode="w" if i == 0 else "a", header=(i == 0), index=False)
    total += len(chunk)
    kept += len(us)
print(f"vaccination_access: {total:,} rows -> {kept:,} U.S. rows")
