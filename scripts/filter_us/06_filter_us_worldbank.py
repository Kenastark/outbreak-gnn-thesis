"""Filter the worldbank table (worldbank.csv) to U.S. rows and save it as worldbank_us.csv."""
import os
import pandas as pd

RAW = "/Users/ikenna/Documents/THESIS/outbreak-gnn-thesis/data/raw"
OUT = "/Users/ikenna/Documents/THESIS/outbreak-gnn-thesis/data/processed"
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(f"{RAW}/worldbank.csv", dtype=str)
us = df[df["location_key"].str.match(r"^US(_|$)", na=False)]
us.to_csv(f"{OUT}/worldbank_us.csv", index=False)
print(f"worldbank: {len(df):,} rows -> {len(us):,} U.S. rows")
