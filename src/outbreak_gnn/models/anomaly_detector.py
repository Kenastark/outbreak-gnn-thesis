"""
Objective 4: Early outbreak / anomaly detection layer.

Consumes the risk-prediction model's outputs (or graph embeddings) and
flags anomalous nodes/timesteps. Candidate approaches per
literature/E_Anomaly_Detection: Isolation Forest (Liu et al. 2008),
autoencoder reconstruction error (Pang et al. 2021).

Key deliverable: lead-time measurement vs a rolling-average baseline —
this is the thesis's core research-question metric.

TODO (Month 5-6).
"""


def detect_anomalies(risk_scores, method: str = "isolation_forest"):
    raise NotImplementedError
