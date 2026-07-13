# Spatiotemporal Graph Neural Networks for Early Outbreak Detection and Risk Prediction in Infectious Disease Surveillance

Master's thesis project (Ikenna Udeani, BF2563). This repo holds the code,
literature, configs, and experiment tracking for the thesis. Written
chapters live in `docs/thesis_drafts/`; the proposal and work plan that
define scope are in `docs/`.

## Core objectives
1. **Proximity graph construction** — build dynamic spatial/mobility graphs
   over U.S. states or counties.
2. **Node-level risk prediction** — spatiotemporal GNN forecasting
   infection risk per node.
3. **Environmental feature ablation** — measure the contribution of
   environmental/contextual covariates.
4. **Anomaly detection** — early-warning layer measuring lead time over
   naive baselines.

## Repository structure

```
docs/                   Proposal, work plan, dataset description, thesis chapter drafts
literature/              23-paper annotated bibliography, organized by theme (A-E), references.bib
data/                    raw / interim / processed / external data (gitignored except structure)
notebooks/               exploratory / prototyping notebooks, numbered by workflow stage
src/outbreak_gnn/        installable package: data, features, models, training, utils
configs/                 YAML configs for data, model, and experiment runs
experiments/             one subfolder per experiment run, with its config + results snapshot
results/                 figures, tables, and logs promoted out of experiments/ for the thesis
tests/                   unit tests for src/outbreak_gnn
scripts/                 one-off utility scripts (e.g. literature download)
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                # installs src/outbreak_gnn as an editable package
```

## Status

- [x] Month 1 — Scope definition + initial literature review (23 papers, `literature/`)
- [ ] Month 2 — ...
- [ ] Month 3 — ...

(Update this checklist as you move through `docs/work_plan/`.)

## Data

The primary dataset is the COVID-19 Open Data Repository (see
`docs/dataset_description/`). Raw data is not committed to this repo —
see `data/README.md` for how to fetch it.

## License

See `LICENSE`. Note this covers the *code* in this repository; it does not
grant any rights to the literature PDFs referenced in `literature/`, which
remain under their original publishers' copyright (see
`literature/README.md`).
