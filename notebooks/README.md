# notebooks/

Exploratory / prototyping notebooks, numbered by workflow stage so the
order tells the story:

- `01_data_exploration.ipynb`
- `02_graph_construction_prototyping.ipynb`
- `03_model_prototyping.ipynb`
- `04_anomaly_detection_prototyping.ipynb`

Keep heavy logic in src/outbreak_gnn/ and import it here — notebooks
should mostly call functions, not define them, so the pipeline stays
testable and reusable in scripts/.
