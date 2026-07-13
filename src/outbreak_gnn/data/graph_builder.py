"""
Objective 1: Proximity graph construction.

Builds the (dynamic) spatial/mobility graph over U.S. states or counties
that all downstream models consume: node set, static + dynamic edge
weights (e.g. geographic adjacency, distance decay, mobility flow).

TODO (Month 2-3): implement graph construction + serialization
(e.g. to PyTorch Geometric `Data`/`HeteroData` objects, one per timestep
or as a temporal edge list).
"""


def build_proximity_graph(resolution: str = "county"):
    """resolution: 'state' or 'county'."""
    raise NotImplementedError
