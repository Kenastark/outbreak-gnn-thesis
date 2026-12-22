"""Step 10: clean the joined county x day table, following the EDA takeaways (docs/decisions.md, D-002).

Inputs  data/interim/panel_joined.parquet, nodes.csv, edges.csv   (from step 9)
Outputs data/processed/panel_clean.parquet   one row per county per day, model-ready
        data/processed/nodes_clean.csv       one row per county, static features
        data/processed/edges.csv             county pairs that share a border

Cleaning rules
  Cases and deaths  rebuilt from the cumulative totals: missing days carry the last total forward,
                    daily counts are the day-to-day difference. A drop in the total (a correction,
                    for example El Paso's -18,817 on 14 Jan 2022) is taken off the days before it in
                    proportion to their counts, going back at least 7 days and far enough that no day
                    loses more than a quarter of its count. Totals still match the corrected total,
                    and no day with a report is turned into a zero.
                    Reporting spells: 7+ days in a row with no new cases reported, after the
                    county's first case. Expected cases in a spell = the state's daily rate (from
                    county-days outside spells and their 28-day aftermath; centred 7-day average; the
                    national rate if under 10% of the state's people count) x county population x a
                    county factor (the county's cases vs its state-rate expectation over the 28 days
                    before the spell, shrunk toward 1 with 5 pseudo-cases, limited to 0.25 to 4).
                    A spell with under 5 expected cases (zero cases then has a 1%+ chance) is left as
                    real zeros. Any other spell is a reporting failure, rebuilt from the late reports:
                    the cases reported above expectation in the 28 days after the spell are taken back
                    from those days (up to the expected spell total) and spread over the spell
                    following the state's curve, so nothing is counted twice. If 75%+ of the expected
                    cases came back late, the spell is a delay: only the late reports are used, nothing
                    is added, and it is flagged `confirmed_gap_filled`. Otherwise the spell is filled up
                    to the expected cases and flagged `confirmed_imputed` (partly or never reported).
                    `target_ok` is False on every day whose count was changed and the 6 days after
                    (leave them out of the training loss and the evaluation; they remain model inputs).
                    Backlog spikes (>= 100 and > 10x the previous 14-day median, which also catches
                    weekly reporting) are spread evenly over the 7 days ending on the spike. A 7-day
                    trailing average then removes the weekday pattern. Target: cases per 100k (7-day
                    average), fixed population.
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
SPELL_MIN_DAYS = 7              # a spell: 7+ days in a row with no new cases reported, after the first case
SPELL_MIN_EXPECTED = 5          # 5+ expected cases: a spell of zeros has under a 1% chance (Poisson)
FACTOR_DAYS, FACTOR_PRIOR = 28, 5   # county vs state factor: 28 days before the spell, shrunk with 5 cases
FACTOR_MIN, FACTOR_MAX = 0.25, 4
CATCHUP_DAYS = 28               # late reports are looked for in the 28 days after a spell
DELAYED_SHARE = 0.75            # 75%+ of the expected cases came back late: the spell was a delay
MIN_REPORTING_SHARE = 0.10      # under 10% of a state's people reporting that day: use the national rate
CORRECTION_MIN_DAYS = 7         # a drop in the total is taken off at least the 7 days before it
CORRECTION_MAX_CUT = 0.25       # ... and enough days that none loses more than 25% of its count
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


def spread_corrections(daily, raw_new, name):
    """Take each drop in a county's total (a negative day) off the days before it, in proportion to their
    counts: at least CORRECTION_MIN_DAYS days, and far enough back that no day loses more than
    CORRECTION_MAX_CUT of its count. Earlier drops are handled first, so the days taken from are never negative."""
    values = np.array(daily, dtype=float)
    reach, removed = [], 0.0
    for a, b in bounds:
        v = values[a:b]                                       # a view: editing v edits values
        for t in np.flatnonzero(v < 0):
            need, v[t] = -v[t], 0.0
            if t == 0:
                continue
            back = np.cumsum(v[t - 1::-1])                   # cases in the last 1, 2, 3, ... days before t
            n = int(np.searchsorted(back, need / CORRECTION_MAX_CUT)) + 1
            n = min(t, max(CORRECTION_MIN_DAYS, n))
            have = back[n - 1]
            if have > 0:
                v[t - n:t] *= 1 - min(need / have, 1.0)
                removed += min(need, have)
                reach.append(n)
    # what the old rule (totals never go down: a drop lowers the days just before it) did, for the record
    cum = pd.Series(np.array(daily, dtype=float), index=panel.index).groupby(key).cumsum()
    old_cum = per_county(cum, lambda s: s[::-1].cummin()[::-1])
    old = (old_cum - per_county(old_cum, lambda s: s.shift(1))).fillna(old_cum)
    reported = np.array(raw_new, dtype=float) > 0
    zeroed = (old.to_numpy() == 0) & reported & (values > 0)
    print(f"{name}: {len(reach):,} drops in the total ({removed:,.0f} cases) taken off the days before them "
          f"(median {np.median(reach) if reach else 0:.0f} days back, 90th percentile {np.percentile(reach, 90) if reach else 0:.0f})")
    print(f"{name}: the old rule would have turned {zeroed.sum():,} reported county-days into zeros "
          f"({np.where(zeroed, values, 0).sum() / max(values.sum(), 1):.2%} of cases)")
    return pd.Series(values, index=panel.index)


def find_spells(daily, no_report):
    """(start, stop) of each run of SPELL_MIN_DAYS+ no-report days after the county's first case (stop exclusive).
    A no-report day has a rebuilt count of 0 and no positive raw report."""
    spells, seen_case, start = [], False, None
    for t in range(len(daily)):
        if seen_case and no_report[t]:
            if start is None:
                start = t
            continue
        if start is not None and t - start >= SPELL_MIN_DAYS:
            spells.append((start, t))
        start = None
        seen_case = seen_case or daily[t] > 0
    if start is not None and len(daily) - start >= SPELL_MIN_DAYS:
        spells.append((start, len(daily)))
    return spells


def daily_rate(values, use):
    """Cases per person per day for each county's state (national rate where too few people were
    reporting), from the county-days where `use` is True, as a centred 7-day average."""
    frame = pd.DataFrame({"state": panel["state_key"].to_numpy(), "date": panel["date"].to_numpy(),
                          "cases": np.where(use, values, 0.0), "people": np.where(use, pop_values, 0.0),
                          "all_people": pop_values})
    smooth = lambda s: s.rolling(7, center=True, min_periods=1).mean()
    st = frame.groupby(["state", "date"])[["cases", "people", "all_people"]].sum()
    nat = frame.groupby("date")[["cases", "people"]].sum()
    nat_rate = smooth(nat["cases"] / nat["people"].replace(0, np.nan)).fillna(0)
    st_rate = st["cases"] / st["people"].replace(0, np.nan)
    too_few = st["people"] < MIN_REPORTING_SHARE * st["all_people"]
    st_rate = st_rate.where(~too_few, nat_rate.reindex(st.index.get_level_values("date")).to_numpy())
    st_rate = st_rate.fillna(0).groupby(level="state").transform(smooth)
    return st_rate.reindex(pd.MultiIndex.from_arrays([panel["state_key"], panel["date"]])).to_numpy()


def fix_spells(daily, raw_new, name):
    """Apply the reporting-spell rule (see the docstring at the top). Returns the new daily counts and
    three flags: delayed spell days, imputed spell days, and every day whose count was changed."""
    values = np.array(daily, dtype=float)
    raw = np.array(raw_new, dtype=float)
    no_report = (values == 0) & ~(raw > 0)
    spells = []
    for a, b in bounds:
        spells += [(a + s0, a + s1, a, b) for s0, s1 in find_spells(values[a:b], no_report[a:b])]
    next_start = {}
    for (s0, s1, a, b), nxt in zip(spells, spells[1:] + [(None, None, None, None)]):
        next_start[s0] = nxt[0] if nxt[2] == a else b             # the next spell of the same county, or its end
    # the state's rate comes from county-days that are neither in a spell nor in the 28 days after one
    # (late reports there would inflate the rate, for example when a whole state restarts at once)
    skip = np.zeros(len(values), dtype=bool)
    for s0, s1, a, b in spells:
        skip[s0:min(s1 + CATCHUP_DAYS, next_start[s0])] = True
    expected = daily_rate(values, ~skip) * pop_values             # cases expected per county-day at the state's rate

    delayed, imputed, changed = (np.zeros(len(values), dtype=bool) for _ in range(3))
    counts = {"delayed": 0, "partly": 0, "lost": 0}
    moved_total = lost_total = 0.0
    for s0, s1, a, b in spells:
        # county factor: all the county's cases in the 28 days before the spell (earlier spells already
        # rebuilt) against the state-rate expectation for the same days, shrunk toward 1
        lo = max(a, s0 - FACTOR_DAYS)
        factor = (values[lo:s0].sum() + FACTOR_PRIOR) / (expected[lo:s0].sum() + FACTOR_PRIOR)
        factor = min(max(factor, FACTOR_MIN), FACTOR_MAX)
        exp_spell = factor * expected[s0:s1]
        missed = exp_spell.sum()
        if missed < SPELL_MIN_EXPECTED:
            continue                                              # plausible quiet spell: real zeros
        p1 = min(s1 + CATCHUP_DAYS, next_start[s0])
        excess = values[s1:p1] - factor * expected[s1:p1]
        positive = np.clip(excess, 0, None)
        moved = min(max(excess.sum(), 0.0), missed)
        if moved > 0 and positive.sum() > 0:
            values[s1:p1] -= moved * positive / positive.sum()   # late reports go back into the spell
            changed[s1:p1] |= positive > 0
        share = moved / missed
        if share >= DELAYED_SHARE:                                # delayed: trust the late reports, add nothing
            values[s0:s1] = moved * exp_spell / missed
            delayed[s0:s1] = True
        else:                                                     # partly or never reported: fill to the expected cases
            values[s0:s1] = exp_spell
            imputed[s0:s1] = True
            lost_total += missed - moved
        changed[s0:s1] = True
        counts["delayed" if share >= DELAYED_SHARE else "partly" if share >= 0.25 else "lost"] += 1
        moved_total += moved
    total = values.sum()
    print(f"{name}: {len(spells):,} spells of {SPELL_MIN_DAYS}+ no-report days | reporting failures: "
          f"{sum(counts.values()):,} (delayed {counts['delayed']:,}, partly {counts['partly']:,}, lost {counts['lost']:,})")
    print(f"{name}: cases moved back from late reports {moved_total:,.0f} | imputed {lost_total:,.0f} "
          f"({lost_total / max(total, 1):.2%} of all cases) | county-days changed {changed.mean():.2%}")
    return pd.Series(values, index=panel.index), delayed, imputed, changed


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
pop_values = pop.to_numpy(dtype=float)

# ---- cases and deaths ---------------------------------------------------------------------
for name in ["confirmed", "deceased"]:
    cum = per_county(panel[f"cumulative_{name}"], lambda s: s.ffill().fillna(0))
    daily = (cum - per_county(cum, lambda s: s.shift(1))).fillna(cum)
    daily = spread_corrections(daily, panel[f"new_{name}"], name)  # drops in the total: no negatives left

    daily, delayed, imputed, changed = fix_spells(daily, panel[f"new_{name}"], name)
    panel[f"{name}_gap_filled"] = delayed
    panel[f"{name}_imputed"] = imputed
    if name == "confirmed":
        confirmed_changed = changed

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
# days whose case count was changed by the spell rule: model inputs, but left out of the training loss
# and the evaluation (with the 6 days after, because the 7-day average still contains them)
panel["target_ok"] = ~per_county(pd.Series(confirmed_changed.astype(float), index=panel.index),
                                 lambda s: s.rolling(7, min_periods=1).max()).astype(bool)
print(f"target_ok: {(~panel['target_ok']).mean():.2%} of county-days excluded from the target")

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
              "confirmed_gap_filled", "confirmed_imputed", "target_ok", "new_deceased_clean", "new_deceased_7d", "deceased_spike", "deceased_gap_filled", "deceased_imputed"]
             + MOB + ["mobility_from_state"] + [c for c in WX if c in panel]
             + ["share_fully_vaccinated", "vax_from_state", "stringency_index"])
panel[keep_cols].rename(columns={"new_confirmed": "new_confirmed_raw"}).to_parquet(OUT / "panel_clean.parquet", index=False)
nodes[["location_key", "fips", "state", "state_key", "county_name", "state_name", "population", "log_density",
       "share_60_plus", "life_expectancy", "latitude", "longitude", "area_sq_km"]].to_csv(OUT / "nodes_clean.csv", index=False)
edges.to_csv(OUT / "edges.csv", index=False)
print(f"saved panel_clean.parquet ({len(panel):,} rows), nodes_clean.csv ({len(nodes):,} counties), edges.csv ({len(edges):,} edges)")