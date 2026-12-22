"""Step 10: clean the joined county x day table, following the EDA takeaways (docs/decisions.md, D-002).

Inputs  data/interim/panel_joined.parquet, nodes.csv, edges.csv   (from step 9)
Outputs data/processed/panel_clean.parquet   one row per county per day, model-ready
        data/processed/nodes_clean.csv       one row per county, static features
        data/processed/edges.csv             county pairs that share a border

Cleaning rules
  Cases and deaths  rebuilt from the cumulative totals: missing days carry the last total forward,
                    totals never go down (a later correction lowers the earlier days), daily counts
                    are the day-to-day difference. Reporting gaps (7 to 90 zero days after the county's
                    first case, ended by a report of at least one case per zero day) are filled by
                    spreading that catch-up report over the gap. Reporting outages (14+ zero days
                    where the state's rate predicts 20+ cases) are treated as missing: a catch-up
                    report (25%+ of the expected cases) is spread over the outage following the
                    state's curve; otherwise the outage is filled with the expected cases and flagged
                    `confirmed_imputed`, and `target_ok` is False for those days and the 6 after
                    (leave them out of the training loss and evaluation). Backlog spikes (>= 100 and > 10x the previous
                    14-day median, which also catches weekly reporting) are spread evenly over the
                    7 days ending on the spike. A 7-day trailing average then removes the weekday
                    pattern. Target: cases per 100k (7-day average), fixed population.
  Mobility          workplaces, retail and recreation, residential. County gaps filled with the
                    state value for the same day, then the county's own neighbouring days; 0
                    (= baseline) before 15 Feb 2020. 7-day trailing average.
  Weather           average temperature, relative humidity, dew point. Short gaps interpolated,
                    other gaps filled with the median of the state's counties that day.
  Vaccination       share of the population fully vaccinated. County data starts 26 Apr 2021, so
                    earlier days use the state share scaled to the county; counties with no or
                    near-zero data use the state share. Totals never go down; capped at 1.
  Policy            state stringency index (Oxford), carried forward.
  Static            population, log density (population / area), share aged 60+, life expectancy
                    (missing counties get the state value). Missing coordinates are the mean of
                    the county's neighbours (used for maps only).
"""
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path("/Users/ikenna/Documents/THESIS/outbreak-gnn-thesis")
INTERIM = PROJECT / "data" / "interim"
OUT = PROJECT / "data" / "processed"

SPIKE_MULT, SPIKE_MIN, SPREAD_DAYS = 10, 100, 7
GAP_MIN_DAYS, GAP_MAX_DAYS = 7, 90         # reporting gaps: zero runs of 7 to 90 days
OUTAGE_MIN_DAYS, OUTAGE_MIN_EXPECTED = 14, 20   # outages: 14+ zero days where the state's rate predicts 20+ cases
OUTAGE_CATCHUP_SHARE = 0.25                  # a report this share of the expected cases is a catch-up
VAX_START = pd.Timestamp("2020-12-14")      # first U.S. vaccinations
MOBILITY_START = pd.Timestamp("2020-02-15")  # Google baseline period ends here

panel = pd.read_parquet(INTERIM / "panel_joined.parquet").sort_values(["location_key", "date"]).reset_index(drop=True)
nodes = pd.read_csv(INTERIM / "nodes.csv", dtype={"location_key": str, "fips": str, "state": str})
nodes = nodes[nodes["keep"]].copy()
edges = pd.read_csv(INTERIM / "edges.csv", dtype=str)
key = panel["location_key"]
by_county = panel.groupby("location_key")
print(f"cleaning {len(panel):,} rows for {key.nunique():,} counties")


def per_county(series, func):
    """Apply func to each county's series (rows are sorted by county, then date)."""
    return series.groupby(key).transform(func)


def spread_spikes(values, flags):
    """Replace each spike day and the days before it with their average (totals are kept)."""
    v = values.copy()
    for t in np.flatnonzero(flags):
        lo = max(0, t - SPREAD_DAYS + 1)
        v[lo:t + 1] = v[lo:t + 1].sum() / (t + 1 - lo)
    return v


def spread_gaps(values):
    """A report that ends a run of zero days is a catch-up when the county already had cases before the
    run, the run is at least GAP_MIN_DAYS long, and the report is at least one case per zero day. The
    report is spread evenly over the zero days and the report day (totals are kept). Zeros before a
    county's first case, and short quiet spells ended by a small report, are left as real zeros."""
    v, filled = values.copy(), np.zeros(len(values), dtype=bool)
    seen_case, run = False, 0
    for t in range(len(v)):
        if v[t] == 0:
            run += seen_case
            continue
        if seen_case and run >= GAP_MIN_DAYS and v[t] >= run:
            k = min(run, GAP_MAX_DAYS)
            v[t - k:t + 1] = v[t] / (k + 1)
            filled[t - k:t + 1] = True
        seen_case, run = True, 0
    return v, filled


def zero_runs(values):
    """(start, stop) of each run of zero days after the county's first case; stop is exclusive."""
    runs, seen_case, start = [], False, None
    for t, v in enumerate(values):
        if v == 0:
            if seen_case and start is None:
                start = t
        else:
            if start is not None:
                runs.append((start, t))
            seen_case, start = True, None
    if start is not None:
        runs.append((start, len(values)))
    return runs


def state_rate(daily, use):
    """Cases per person per day in each state on each day, from the counties where `use` is True."""
    g = [panel["state_key"], panel["date"]]
    cases = daily.where(use, 0).groupby(g).transform("sum")
    people = pop.where(use, 0).groupby(g).transform("sum")
    return (cases / people.replace(0, np.nan)).fillna(0)


def fix_outages(daily):
    """Zero runs that the state's case rate makes implausible are reporting outages, not zero cases.
    A run of OUTAGE_MIN_DAYS+ zero days counts as an outage when, at the state's rate, the county
    should have had OUTAGE_MIN_EXPECTED+ cases. If the report that ends it is a catch-up (at least
    OUTAGE_CATCHUP_SHARE of the expected cases), that report is spread over the outage following the
    state's daily curve (totals kept). Otherwise the cases were never reported: the outage is filled
    with the expected cases (state rate from counties that were reporting, times the county's population)."""
    values = np.array(daily, dtype=float)
    expected = np.array(state_rate(daily, pd.Series(True, index=panel.index)) * pop)
    outage = np.zeros(len(values), dtype=bool)
    found = []
    for a, b in bounds:
        for s0, s1 in zero_runs(values[a:b]):
            if s1 - s0 >= OUTAGE_MIN_DAYS and expected[a + s0:a + s1].sum() >= OUTAGE_MIN_EXPECTED:
                outage[a + s0:a + s1] = True
                found.append((a + s0, a + s1, b))
    # second pass: state rate from the counties that were reporting that day
    expected = np.array(state_rate(daily, pd.Series(~outage, index=panel.index)) * pop)
    spread, imputed = np.zeros(len(values), dtype=bool), np.zeros(len(values), dtype=bool)
    for s0, s1, b in found:
        exp_run = expected[s0:s1].sum()
        if s1 < b and values[s1] >= OUTAGE_CATCHUP_SHARE * exp_run:
            w = expected[s0:s1 + 1]
            w = w / w.sum() if w.sum() > 0 else np.full(len(w), 1 / len(w))
            values[s0:s1 + 1] = values[s1] * w
            spread[s0:s1 + 1] = True
        else:
            values[s0:s1] = expected[s0:s1]
            imputed[s0:s1] = True
    print(f"outages: {len(found):,} runs in {len(set(key.to_numpy()[[f[0] for f in found]])):,} counties | "
          f"catch-up spread: {spread.mean():.2%} of county-days | imputed from the state rate: {imputed.mean():.2%}")
    return pd.Series(values, index=panel.index), spread, imputed


starts = np.flatnonzero(np.r_[True, key.to_numpy()[1:] != key.to_numpy()[:-1]])
bounds = list(zip(starts, np.r_[starts[1:], len(panel)]))

# ---- static features --------------------------------------------------------------------
nodes["log_density"] = np.log10(nodes["population"] / nodes["area_sq_km"])
nodes["share_60_plus"] = nodes["share_60_plus"].fillna(nodes.groupby("state")["share_60_plus"].transform("mean"))
nodes["life_expectancy"] = (nodes["life_expectancy"].fillna(nodes["life_expectancy_state"])
                            .fillna(nodes.groupby("state")["life_expectancy"].transform("mean")))
for col in ["latitude", "longitude"]:
    lookup = nodes.set_index("fips")[col]
    neighbour_mean = edges.assign(v=edges["target_fips"].map(lookup)).groupby("source_fips")["v"].mean()
    nodes[col] = nodes[col].fillna(nodes["fips"].map(neighbour_mean))
POP = nodes.set_index("location_key")["population"]
STATE_POP = nodes.groupby("state_key")["state_population"].first()
pop = key.map(POP)

# ---- cases and deaths ---------------------------------------------------------------------
for name in ["confirmed", "deceased"]:
    cum = per_county(panel[f"cumulative_{name}"], lambda s: s.ffill().fillna(0))
    cum = per_county(cum, lambda s: s[::-1].cummin()[::-1])          # totals never go down
    daily = (cum - per_county(cum, lambda s: s.shift(1))).fillna(cum).clip(lower=0)

    gap_values, gap_flags = np.array(daily, dtype=float), np.zeros(len(daily), dtype=bool)
    for a, b in bounds:
        gap_values[a:b], gap_flags[a:b] = spread_gaps(gap_values[a:b])
    daily = pd.Series(gap_values, index=panel.index)
    panel[f"{name}_gap_filled"] = gap_flags
    if name == "confirmed":
        daily, out_spread, out_imputed = fix_outages(daily)
        panel["confirmed_gap_filled"] |= out_spread
        panel["confirmed_imputed"] = out_imputed
    n_gaps = int((np.diff(gap_flags.astype(int), prepend=0) == 1).sum())
    print(f"{name}: {n_gaps:,} catch-up reports spread over their reporting gaps "
          f"({gap_flags.mean():.2%} of county-days)")

    base = per_county(daily, lambda s: s.shift(1).rolling(14, min_periods=7).median())
    spike = (daily >= SPIKE_MIN) & (daily > SPIKE_MULT * base.clip(lower=1))
    values, flags = np.array(daily, dtype=float), np.array(spike, dtype=bool)   # copies we can edit
    for a, b in bounds:
        values[a:b] = spread_spikes(values[a:b], flags[a:b])

    panel[f"new_{name}_clean"] = values
    panel[f"new_{name}_7d"] = per_county(panel[f"new_{name}_clean"], lambda s: s.rolling(7, min_periods=1).mean())
    panel[f"{name}_spike"] = spike
    no_data = per_county(panel[f"cumulative_{name}"], lambda s: s.isna().all())
    panel.loc[no_data, [f"new_{name}_clean", f"new_{name}_7d"]] = np.nan   # never reported: keep missing
    print(f"{name}: {spike.sum():,} spike days spread over {SPREAD_DAYS} days")

panel["cases_per_100k_7d"] = panel["new_confirmed_7d"] / pop * 1e5
# days whose case count is reconstructed rather than reported: use as model input, but leave out of
# the training loss and the evaluation (the 7-day window around them is affected too)
panel["target_ok"] = ~per_county(panel["confirmed_imputed"].astype(float),
                                 lambda s: s.rolling(7, min_periods=1).max()).astype(bool)

# ---- mobility -----------------------------------------------------------------------------
MOB = [c for c in panel.columns if c.startswith("mobility_") and not c.endswith("_state")]
before = panel["date"] < MOBILITY_START
panel["mobility_from_state"] = False
for col in MOB:
    raw = panel[col]
    filled = raw.fillna(panel[f"{col}_state"])
    panel["mobility_from_state"] |= raw.isna() & filled.notna()
    filled = filled.mask(before & filled.isna(), 0)                               # baseline period = 0
    filled = per_county(filled, lambda s: s.interpolate(limit_area="inside").ffill())
    panel[col] = per_county(filled.fillna(0), lambda s: s.rolling(7, min_periods=1).mean())
print(f"mobility: {panel['mobility_from_state'].mean():.1%} of county-days use a state value")

# ---- weather ------------------------------------------------------------------------------
WX = ["average_temperature_celsius", "relative_humidity", "dew_point"]
for col in [c for c in WX if c in panel]:
    filled = per_county(panel[col], lambda s: s.interpolate(limit=7, limit_area="inside"))
    state_median = filled.groupby([panel["state_key"], panel["date"]]).transform("median")
    panel[col] = filled.fillna(state_median)
    print(f"{col}: {panel[col].isna().mean():.2%} still missing")

# ---- vaccination --------------------------------------------------------------------------
VAX = "cumulative_persons_fully_vaccinated"
state_pop = panel["state_key"].map(STATE_POP)
county_share = (per_county(panel[VAX], lambda s: s.cummax()) / pop).clip(0, 1)
county_share = per_county(county_share, lambda s: s.ffill())                     # gaps after the first report
state_share = (per_county(panel[f"{VAX}_state"], lambda s: s.cummax().ffill()) / state_pop).clip(0, 1).fillna(0)

started = per_county(county_share, lambda s: s.notna().cummax())                 # True from the first county report
first_day = started & ~per_county(started, lambda s: s.shift(1, fill_value=False))
ratio = (county_share / state_share.replace(0, np.nan)).where(first_day)
ratio = per_county(ratio, lambda s: s.ffill().bfill()).clip(0.2, 3).fillna(1)     # county vs state on its first day

share = county_share.where(started, state_share * ratio)                         # before county data: scaled state share
no_data = per_county(county_share.fillna(0), lambda s: s.max()) < 0.01            # never reported or stuck near 0
share = share.where(~no_data, state_share)
share = share.where(panel["date"] >= VAX_START, 0).clip(0, 1)
panel["share_fully_vaccinated"] = share
panel["vax_from_state"] = (no_data | ~started) & (panel["date"] >= VAX_START)
print(f"vaccination: {no_data.groupby(key).first().sum()} counties use the state share throughout")

# ---- policy -------------------------------------------------------------------------------
panel["stringency_index"] = per_county(panel["stringency_index_state"], lambda s: s.ffill()).fillna(0)

# ---- save ---------------------------------------------------------------------------------
keep_cols = (["location_key", "state_key", "date",
              "new_confirmed", "new_confirmed_clean", "new_confirmed_7d", "cases_per_100k_7d", "confirmed_spike",
              "confirmed_gap_filled", "confirmed_imputed", "target_ok", "new_deceased_clean", "new_deceased_7d", "deceased_spike", "deceased_gap_filled"]
             + MOB + ["mobility_from_state"] + [c for c in WX if c in panel]
             + ["share_fully_vaccinated", "vax_from_state", "stringency_index"])
panel[keep_cols].rename(columns={"new_confirmed": "new_confirmed_raw"}).to_parquet(OUT / "panel_clean.parquet", index=False)
nodes[["location_key", "fips", "state", "state_key", "county_name", "state_name", "population", "log_density",
       "share_60_plus", "life_expectancy", "latitude", "longitude", "area_sq_km"]].to_csv(OUT / "nodes_clean.csv", index=False)
edges.to_csv(OUT / "edges.csv", index=False)
print(f"saved panel_clean.parquet ({len(panel):,} rows), nodes_clean.csv ({len(nodes):,} counties), edges.csv ({len(edges):,} edges)")
