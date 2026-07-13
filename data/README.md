# data/

Not committed to git except this README and folder structure (`.gitkeep`
files) — raw/interim/processed data is either too large for GitHub or
regenerable from `scripts/` + `src/outbreak_gnn/data/`.

- `raw/`        — untouched downloads (COVID-19 Open Data Repository, mobility data, etc.)
- `interim/`    — intermediate cleaned data, not yet graph-structured
- `processed/`  — final model-ready tensors/graphs
- `external/`   — reference data you didn't generate (shapefiles, FIPS lookups, population counts) — small reference files here CAN be committed if useful for reproducibility

To regenerate `raw/`: `python -m outbreak_gnn.data.download` (once implemented — see Month 2 of the work plan).
