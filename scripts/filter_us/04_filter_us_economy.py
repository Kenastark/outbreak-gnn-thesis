"""Filter the economy table (economy.csv) to U.S. rows and save it as economy_us.csv."""
import os
import pandas as pd

RAW = "/Users/ikenna/Documents/THESIS/outbreak-gnn-thesis/data/raw"
OUT = "/Users/ikenna/Documents/THESIS/outbreak-gnn-thesis/data/processed"
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(f"{RAW}/economy.csv", dtype=str)
us = df[df["location_key"].str.match(r"^US(_|$)", na=False)]
us.to_csv(f"{OUT}/economy_us.csv", index=False)
print(f"economy: {len(df):,} rows -> {len(us):,} U.S. rows")
