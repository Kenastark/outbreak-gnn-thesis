# Decision log

## D-001: Static adjacency graph (17 Dec 2026)

**Decision:** The model uses a static graph. Nodes are U.S. counties; edges come from the
2010 Census county adjacency file and are the same on every day.

**Alternatives considered:**
- Dynamic graph with mobility-weighted edges (edge weights change daily)
- Dynamic graph from county-to-county travel flows (e.g. SafeGraph O-D data)
- Learned adjacency (e.g. Graph WaveNet, AGCRN)

**Why:**
- The research questions (graph vs no graph; value of environmental features) do not need a dynamic graph.
- Google mobility in our data is per county, not between counties, so it cannot define edges; it stays a node feature.
- Lower risk for the timeline and for Colab T4 limits; a fixed graph keeps the comparison with the graph-free control fair.

**Consequences:**
- Mobility, weather, vaccination and density are node features.
- Mobility-weighted edges may be run later as an optional ablation (static vs mobility-weighted).
- Thesis wording: "spatiotemporal GNN on a static county adjacency graph", not "dynamic graph".
- Closes open item 2 from the 1 Dec review.


## D-002: Data sources, features and cleaning rules (17 Dec 2026, updated 22 Dec 2026)

**Nodes:** counties in the 50 states + DC that have case data and appear in the 2010 adjacency file
(FIPS renames 02270 -> 02158 and 46113 -> 46102 applied). Territories, city keys (SFO, ATL, NYC)
and 4 Alaska counties without case data are excluded.

**Kept:** cases and deaths (epidemiology); population, share aged 60+, density from population / area
(demographics, geography); life expectancy (health); mobility workplaces, retail and recreation,
residential; average temperature, relative humidity, dew point (weather); share fully vaccinated;
state stringency index (Oxford).

**Dropped:** economy, worldbank, emergency declarations (ends 1 Jul 2020), hospitalizations (state
level), search trends (sparse, no clear lead), by age, by sex, vaccination search (5 states),
vaccination access (snapshot), aggregated (no county rows); tested and recovered (empty at county level);
transit, parks and grocery mobility; snowfall, rainfall, min/max temperature.

**Cleaning:** see the docstring of scripts/panel/10_clean_panel.py.
Reporting spells (22 Dec 2026, replaces the earlier gap and outage rules): a spell is 7+ days in a row with no new cases reported, after a county's first case. Expected cases = the state's daily rate (from counties outside spells and their 28-day aftermath, centred 7-day average; the national rate if under 10% of the state's people count) x county population x a county factor (the county vs its state over the 28 days before, shrunk toward 1 with 5 pseudo-cases, limited to 0.25 to 4). Spells with under 5 expected cases are real zeros. Other spells are reporting failures: cases reported above expectation in the 28 days after are moved back into the spell, so nothing is counted twice. If 75%+ came back, the spell is a delay (confirmed_gap_filled, nothing added); otherwise it is filled to the expected cases (confirmed_imputed). Validated with the 28-day catch-up check in notebook 20.

Corrections (22 Dec 2026, replaces "totals never go down"): a drop in a county's total is taken off the days before it in proportion to their counts, going back at least 7 days and far enough that no day loses more than 25%. The old rule took the whole drop from the days just before it, which turned real reports into zeros (El Paso: -18,817 on 14 Jan 2022 zeroed early December 2021 to 14 Jan 2022).

**Consequences for modelling (D-002):**
- `target_ok` is a mask: training loss, forecast metrics, outbreak onsets and alarms use only days where it is True, for every model including baselines. `confirmed_imputed` and `confirmed_gap_filled` are added as input features (count reconstructed).
- Sensitivity check (Step 22): rerun the GNN vs graph-free comparison without counties that have more than 10% reconstructed days (`confirmed_imputed` or `confirmed_gap_filled`).