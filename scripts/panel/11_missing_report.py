"""Step 11: check what is missing before and after cleaning, inside the study window.

Inputs  data/interim/nodes.csv, data/interim/panel_joined.parquet   (step 9)
        data/processed/panel_clean.parquet, nodes_clean.csv         (step 10)
Outputs results/tables/dropped_counties.csv     every dropped county and why
        results/tables/missing_before_after.csv % missing per column, before and after cleaning
        results/tables/imputed_share.csv        % of county-days filled from state values or spread spikes
"""
from pathlib import Path

import pandas as pd
import yaml

PROJECT = Path("/Users/ikenna/Documents/THESIS/outbreak-gnn-thesis")
TABLES = PROJECT / "results" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)

cfg = yaml.safe_load(open(PROJECT / "configs" / "data_config.yaml"))
START, END = pd.Timestamp(cfg["date_range"]["start"]), pd.Timestamp(cfg["date_range"]["end"])

nodes = pd.read_csv(PROJECT / "data" / "interim" / "nodes.csv", dtype={"fips": str})
before = pd.read_parquet(PROJECT / "data" / "interim" / "panel_joined.parquet")
after = pd.read_parquet(PROJECT / "data" / "processed" / "panel_clean.parquet")
static = pd.read_csv(PROJECT / "data" / "processed" / "nodes_clean.csv")
before = before[before["date"].between(START, END)]
after = after[after["date"].between(START, END)]

# 1. dropped counties
dropped = nodes.loc[~nodes["keep"], ["location_key", "county_name", "state", "drop_reason"]]
dropped.to_csv(TABLES / "dropped_counties.csv", index=False)
print(f"counties kept: {nodes['keep'].sum():,} | dropped: {len(dropped):,}")
print(dropped["drop_reason"].value_counts().to_string(), "\n")

# 2. missing values per column, before and after
def pct_missing(df):
    cols = [c for c in df.columns if c not in ("location_key", "state_key", "date") and df[c].dtype != bool]
    return df[cols].isna().mean().mul(100).round(2)

report = pd.concat({"pct_missing_before": pct_missing(before), "pct_missing_after": pct_missing(after)}, axis=1)
report.index.name = "column"
report.to_csv(TABLES / "missing_before_after.csv")
print(f"Missing values in the study window ({START.date()} to {END.date()}), % of county-days:")
print(report.to_string(), "\n")

print("Static features, % of counties missing:")
print(static.isna().mean().mul(100).round(2).to_string(), "\n")

# 3. how much was imputed or spread
flags = [c for c in after.columns if after[c].dtype == bool]
shares = after[flags].copy()
if "target_ok" in shares:
    shares["excluded_from_target"] = ~shares.pop("target_ok")   # report the share left out, not kept
imputed = shares.mean().mul(100).round(2).rename("pct_of_county_days")
imputed.to_csv(TABLES / "imputed_share.csv")
print("Share of county-days that were filled, spread, imputed or excluded from the target:")
print(imputed.to_string())
print(f"\ntables saved to {TABLES}")
