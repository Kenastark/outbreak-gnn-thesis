"""Filter the emergency_declarations table (lawatlas-emergency-declarations.csv) to U.S. rows and save it as emergency_declarations_us.csv."""
import os
import pandas as pd

RAW = "/Users/ikenna/Documents/THESIS/outbreak-gnn-thesis/data/raw"
OUT = "/Users/ikenna/Documents/THESIS/outbreak-gnn-thesis/data/processed"
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(f"{RAW}/lawatlas-emergency-declarations.csv", dtype=str)
us = df[df["location_key"].str.match(r"^US(_|$)", na=False)]
us.to_csv(f"{OUT}/emergency_declarations_us.csv", index=False)
print(f"emergency_declarations: {len(df):,} rows -> {len(us):,} U.S. rows")
