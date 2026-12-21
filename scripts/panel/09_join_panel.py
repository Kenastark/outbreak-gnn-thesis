"""Step 9: give every county one ID in every dataset, then join the kept sources into one table.

Inputs
  data/processed/<table>_us.csv          U.S. tables made by scripts/filter_us
  data/external/county_adjacency2010.txt Census 2010 county adjacency file
  configs/data_config.yaml               study window and adjacency file path

Outputs (data/interim/)
  nodes.csv            one row per county: kept or dropped (with the reason), plus static features
  edges.csv            county pairs that share a border (kept counties only)
  panel_joined.parquet one row per kept county per day, raw values (cleaned in step 10)

Which sources and columns are kept follows the EDA takeaways (docs/decisions.md, D-002).
Run:  python scripts/panel/09_join_panel.py      (needs pandas, pyarrow, pyyaml)
"""
from pathlib import Path

import pandas as pd
import yaml

PROJECT = Path("/Users/ikenna/Documents/THESIS/outbreak-gnn-thesis")
DATA = PROJECT / "data" / "processed"
INTERIM = PROJECT / "data" / "interim"
INTERIM.mkdir(parents=True, exist_ok=True)

# ---- settings from the config file -------------------------------------------------------
cfg = yaml.safe_load(open(PROJECT / "configs" / "data_config.yaml"))
dates = cfg["date_range"]
START = pd.Timestamp(dates["start"]) - pd.Timedelta(f'{dates.get("buffer_before_days", 28)}D')  # input-window history
END = pd.Timestamp(dates["end"]) + pd.Timedelta(f'{dates.get("buffer_after_days", 14)}D')      # forecast-horizon targets
ADJ_FILE = PROJECT / cfg["graph"].get("adjacency_file", "data/external/county_adjacency2010.txt")
print(f"panel dates: {START.date()} to {END.date()} (study window plus buffers)")

COUNTY_RE = r"^US_[A-Z]{2}_\d{5}$"
STATE_RE = r"^US_[A-Z]{2}$"
TERRITORIES = {"PR", "GU", "VI", "AS", "MP", "UM"}

# County FIPS codes in the 2010 adjacency file that were renamed before 2020 (old -> new)
FIPS_RENAMES = {
    "02270": "02158",  # Wade Hampton Census Area -> Kusilvak Census Area, AK (2015)
    "46113": "46102",  # Shannon County -> Oglala Lakota County, SD (2015)
}

# Columns kept from each daily table (decisions from the EDA takeaways)
DAILY = {
    "epidemiology": ["new_confirmed", "cumulative_confirmed", "new_deceased", "cumulative_deceased"],
    "mobility": ["mobility_workplaces", "mobility_retail_and_recreation", "mobility_residential"],
    "weather": ["average_temperature_celsius", "relative_humidity", "dew_point"],
    "vaccinations": ["cumulative_persons_fully_vaccinated"],
}
# Daily columns also taken at state level, to fill county gaps in step 10
STATE_FILL = {
    "mobility": DAILY["mobility"],
    "vaccinations": DAILY["vaccinations"],
    "government_response": ["stringency_index"],   # state level only
}


def read_table(name, cols, daily=True):
    """Read one *_us.csv file: only the given columns, only dates inside the panel window."""
    path = DATA / f"{name}_us.csv"
    header = pd.read_csv(path, nrows=0).columns
    use = ["location_key"] + (["date"] if daily else []) + [c for c in cols if c in header]
    df = pd.read_csv(path, usecols=use, dtype={"location_key": str})
    if daily:
        df["date"] = pd.to_datetime(df["date"])
        df = df[df["date"].between(START, END)]
    return df


def only(df, pattern):
    return df[df["location_key"].str.match(pattern, na=False)]


# ---- 1. the county list (node set) ---------------------------------------------------------
index = only(read_table("index", ["subregion1_name", "subregion2_name"], daily=False), COUNTY_RE)
nodes = index.rename(columns={"subregion1_name": "state_name", "subregion2_name": "county_name"})
nodes["state"] = nodes["location_key"].str[3:5]
nodes["fips"] = nodes["location_key"].str[-5:]
nodes["drop_reason"] = ""

# adjacency file: tab separated, the county name and FIPS are only written on a county's first line
adj = pd.read_csv(ADJ_FILE, sep="\t", header=None, dtype=str, encoding="latin-1",
                  names=["county", "fips", "neighbor", "neighbor_fips"])
adj["fips"] = adj["fips"].ffill()
adj = adj[["fips", "neighbor_fips"]].replace(FIPS_RENAMES)
adj_fips = set(adj["fips"])

epi_keys = set(read_table("epidemiology", [], daily=False)["location_key"])
demo = read_table("demographics", ["population", "population_age_60_69", "population_age_70_79",
                                   "population_age_80_and_older"], daily=False)
has_pop = set(demo.loc[demo["population"].notna(), "location_key"])


def drop(mask, reason):
    """Mark counties as dropped (keeping the first reason that applies)."""
    mask = mask & (nodes["drop_reason"] == "")
    nodes.loc[mask, "drop_reason"] = reason
    print(f"  dropped {mask.sum():>4} counties: {reason}")


print(f"county keys in the index: {len(nodes):,}")
drop(nodes["state"].isin(TERRITORIES), "territory (outside 50 states + DC)")
drop(~nodes["fips"].isin(adj_fips), "not in the 2010 adjacency file")
drop(~nodes["location_key"].isin(epi_keys), "no case data")
drop(~nodes["location_key"].isin(has_pop), "no population")
nodes["keep"] = nodes["drop_reason"] == ""
print(f"counties kept: {nodes['keep'].sum():,}")

extra = sorted(f for f in adj_fips - set(nodes["fips"]) if f[:2] not in {"60", "66", "69", "72", "78"})
if extra:
    print(f"adjacency counties not in the index (ignored): {len(extra)}, e.g. {extra[:10]}")

# ---- 2. static features per county ----------------------------------------------------------
states = only(demo, STATE_RE).rename(columns={"location_key": "state_key", "population": "state_population"})
demo = only(demo, COUNTY_RE)
age = ["population_age_60_69", "population_age_70_79", "population_age_80_and_older"]
demo["share_60_plus"] = demo[age].sum(axis=1, min_count=3) / demo["population"]

geo = only(read_table("geography", ["latitude", "longitude", "area_sq_km"], daily=False), COUNTY_RE)
health = read_table("health", ["life_expectancy"], daily=False)
life_state = only(health, STATE_RE).rename(columns={"location_key": "state_key", "life_expectancy": "life_expectancy_state"})
health = only(health, COUNTY_RE)

nodes["state_key"] = "US_" + nodes["state"]
nodes = (nodes.merge(demo[["location_key", "population", "share_60_plus"]], on="location_key", how="left")
              .merge(geo, on="location_key", how="left")
              .merge(health, on="location_key", how="left")
              .merge(life_state, on="state_key", how="left")
              .merge(states[["state_key", "state_population"]], on="state_key", how="left"))
nodes.to_csv(INTERIM / "nodes.csv", index=False)

# ---- 3. edges between kept counties --------------------------------------------------------
kept_fips = set(nodes.loc[nodes["keep"], "fips"])
edges = adj[(adj["fips"] != adj["neighbor_fips"]) & adj["fips"].isin(kept_fips) & adj["neighbor_fips"].isin(kept_fips)]
edges = edges.rename(columns={"fips": "source_fips", "neighbor_fips": "target_fips"}).drop_duplicates()
edges.to_csv(INTERIM / "edges.csv", index=False)
isolated = sorted(kept_fips - set(edges["source_fips"]))
print(f"edges (both directions): {len(edges):,} | counties with no neighbour (islands): {isolated}")

# ---- 4. one row per kept county per day, then join every source ----------------------------
kept = nodes.loc[nodes["keep"], ["location_key", "state_key"]]
calendar = pd.DataFrame({"date": pd.date_range(START, END, freq="D")})
panel = kept.merge(calendar, how="cross")
print(f"panel grid: {len(kept):,} counties x {len(calendar)} days = {len(panel):,} rows")

for name, cols in DAILY.items():
    df = only(read_table(name, cols), COUNTY_RE)
    panel = panel.merge(df, on=["location_key", "date"], how="left")
    print(f"  joined {name}: {[c for c in cols if c in df.columns]}")

for name, cols in STATE_FILL.items():
    df = only(read_table(name, cols), STATE_RE).rename(columns={"location_key": "state_key"})
    df = df.rename(columns={c: f"{c}_state" for c in cols})
    panel = panel.merge(df, on=["state_key", "date"], how="left")
    print(f"  joined state-level {name}: {[c for c in df.columns if c.endswith('_state')]}")

panel = panel.sort_values(["location_key", "date"]).reset_index(drop=True)
panel.to_parquet(INTERIM / "panel_joined.parquet", index=False)
print(f"saved {len(panel):,} rows x {panel.shape[1]} columns to data/interim/panel_joined.parquet")
