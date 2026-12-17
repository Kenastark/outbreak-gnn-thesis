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
