"""
Objective 2: Node-level risk prediction model.

Main spatiotemporal GNN architecture (see literature/B_Spatiotemporal_GNN
and literature/C_GNN_Epidemic_Forecasting for architectural precedents:
DCRNN, STGCN, Cola-GNN, STAN, EpiGNN).

TODO (Month 3-4).
"""

import torch.nn as nn


class SpatiotemporalGNN(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        raise NotImplementedError
