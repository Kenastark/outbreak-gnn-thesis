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


## D-002: Data sources, features and cleaning rules (17 Dec 2026)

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
Reporting gaps: a report that ends 7 to 90 zero days (after the county's first case) and is at least one case per zero day is spread over the gap; flagged as confirmed_gap_filled.
Reporting outages: 14+ zero days (after the county's first case) where the state's rate predicts 20+ cases are treated as missing. A catch-up report (25%+ of the expected cases) is spread over the outage following the state's daily curve; otherwise the outage is filled with the expected cases (state rate from reporting counties x county population) and flagged confirmed_imputed. target_ok is False for imputed days and the 6 days after; these days are model inputs but are left out of the training loss and the evaluation.

**Consequences for modelling (D-002):**
- `target_ok` is a mask: training loss, forecast metrics, outbreak onsets and alarms use only days where it is True, for every model including baselines. `confirmed_imputed` is added as an input feature.
- Sensitivity check (Step 22): rerun the GNN vs graph-free comparison without counties that have more than 10% imputed days.