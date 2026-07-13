# Literature Review — Month 1
## Spatiotemporal Graph Neural Networks for Early Outbreak Detection and Risk Prediction in Infectious Disease Surveillance

This list covers the three areas specified in your Month 1 work plan — **Graph Neural Networks (GNNs)**, **spatiotemporal modelling**, and **epidemiological forecasting** — plus a short section on anomaly detection methods, since these directly support Objective 4 (early outbreak/anomaly detection layer). It totals 23 papers, within your 15–25 target range. Each entry has a one/two-line summary and a note on why it matters for your specific methodology (proximity graph construction, node-level risk prediction, environmental ablation, anomaly detection).

---

## A. Foundational Graph Neural Network Architectures

**1. Kipf, T. N., & Welling, M. (2017).** Semi-Supervised Classification with Graph Convolutional Networks. *ICLR 2017.*
The original Graph Convolutional Network (GCN) paper — a first-order spectral approximation that propagates and aggregates neighbour features layer by layer.
*Relevance:* This is the baseline GNN layer your Objective 2 architecture will likely build on or benchmark against.

**2. Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., & Bengio, Y. (2018).** Graph Attention Networks. *ICLR 2018.*
Introduces masked self-attention over graph neighbourhoods so nodes can weight neighbours unequally, without needing the full graph structure upfront.
*Relevance:* GAT-style attention is a natural fit for weighting mobility-edge importance between zones — several epidemic-forecasting papers below build directly on it (e.g., STAN).

**3. Hamilton, W. L., Ying, R., & Leskovec, J. (2017).** Inductive Representation Learning on Large Graphs. *NeurIPS 2017.*
Proposes GraphSAGE, an inductive framework that learns aggregation functions rather than fixed per-node embeddings, so it generalises to unseen nodes/graphs.
*Relevance:* Useful if your proximity graphs change composition over time (e.g., new counties/zones or reporting changes) — inductive capability matters for a dynamic surveillance graph.

**4. Wu, Z., Pan, S., Chen, F., Long, G., Zhang, C., & Yu, P. S. (2021).** A Comprehensive Survey on Graph Neural Networks. *IEEE Transactions on Neural Networks and Learning Systems, 32*(1), 4–24.
A widely cited taxonomy of GNNs into recurrent, convolutional, autoencoder, and spatial-temporal categories.
*Relevance:* Good anchor citation for your literature review's GNN background section and taxonomy discussion.

---

## B. Spatiotemporal / Dynamic Graph Neural Networks

**5. Li, Y., Yu, R., Shahabi, C., & Liu, Y. (2018).** Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting. *ICLR 2018.*
Models spatiotemporal forecasting as a diffusion process on a directed graph, combining bidirectional random-walk graph convolutions with an RNN encoder-decoder (DCRNN).
*Relevance:* A template for combining a "diffusion on a graph" framing with dynamic case data — directly analogous to modelling disease spread as diffusion across a mobility graph.

**6. Yu, B., Yin, H., & Zhu, Z. (2018).** Spatio-Temporal Graph Convolutional Networks: A Deep Learning Framework for Traffic Forecasting. *IJCAI 2018*, 3634–3640.
Introduces STGCN, stacking graph convolution (spatial) and gated temporal convolution (temporal) blocks instead of RNNs, for faster training.
*Relevance:* A common architectural baseline in later epidemic-GNN papers (e.g., MSGNN, MPSTAN cite it) and a candidate architecture for your temporal/dynamic GNN in Objective 2.

**7. Rossi, E., Chamberlain, B., Frasca, F., Eynard, D., Monti, F., & Bronstein, M. (2020).** Temporal Graph Networks for Deep Learning on Dynamic Graphs. *ICML 2020 Workshop on Graph Representation Learning.*
Proposes TGN, a general framework using memory modules plus graph operators for continuous-time dynamic graphs, generalising several earlier dynamic-graph models.
*Relevance:* One concrete "temporal GNN variant" your work plan explicitly names as something to study for node-level infection probability estimation.

**8. Al Sahili, Z., & Awad, M. (2023).** Spatio-Temporal Graph Neural Networks: A Survey. *arXiv:2301.10569.*
Surveys STGNN architectures and their design choices for jointly capturing spatial and temporal dependence.
*Relevance:* A focused, up-to-date survey specifically on the "spatiotemporal modelling" pillar of your work plan.

**9. Jin, G., Liang, Y., Fang, Y., Shao, Z., Huang, J., Zhang, J., & Zheng, Y. (2023).** Spatio-Temporal Graph Neural Networks for Predictive Learning in Urban Computing: A Survey. *IEEE Transactions on Knowledge and Data Engineering.* arXiv:2303.14483.
Comprehensive survey of STGNN construction methods and applications across transportation, environment, and public safety domains.
*Relevance:* Covers graph-construction methods (adjacency, mobility-weighted, dynamic edges) directly applicable to your Objective 1 (dynamic proximity graph construction).

---

## C. GNN-Based Epidemic & Pandemic Forecasting

**10. Kapoor, A., Ben, X., Liu, L., Perozzi, B., Barnes, M., Blais, M., & O'Banion, S. (2020).** Examining COVID-19 Forecasting using Spatio-Temporal Graph Neural Networks. *arXiv:2007.03113* (Google Research, MLG Workshop 2020).
Builds a single large-scale spatiotemporal graph of US counties where nodes are mobility-based regions and edges are inter-region mobility flows, then forecasts daily new COVID-19 cases; reports gains over strong time-series baselines.
*Relevance:* The closest existing precedent to your entire framework — US county-level, mobility-based dynamic proximity graph, GNN case forecasting. Essential reading and a strong basis for identifying your research gap (e.g., they do not include an anomaly-detection or environmental-ablation layer).

**11. Deng, S., Wang, S., Rangwala, H., Wang, L., & Ning, Y. (2020).** Cola-GNN: Cross-location Attention based Graph Neural Networks for Long-term ILI Prediction. *CIKM 2020*, 245–254.
Uses a cross-location attention mechanism in a graph message-passing framework to combine geolocation structure with time-series features for long-term influenza-like-illness forecasting across US states and Japan.
*Relevance:* A key baseline for long-horizon epidemic forecasting and for how to encode "location influence" as learned attention rather than fixed distance.

**12. Gao, J., Sharma, R., Qian, C., Glass, L. M., Spaeder, J., Romberg, J., Sun, J., & Xiao, C. (2021).** STAN: Spatio-Temporal Attention Network for Pandemic Prediction Using Real-World Evidence. *Journal of the American Medical Informatics Association, 28*(4), 733–743.
Uses a graph attention network over a location graph (built from geographic proximity and demographic similarity) combined with a transmission-dynamics loss (SIR-based) to predict case counts at county/state level.
*Relevance:* Directly demonstrates combining a GAT-style architecture with an epidemiological (SIR) constraint — relevant to your emphasis on grounding predictions in transmission dynamics, and to constructing graphs from more than just geography (demographic similarity as an edge feature).

**13. Panagopoulos, G., Nikolentzos, G., & Vazirgiannis, M. (2021).** Transfer Graph Neural Networks for Pandemic Forecasting. *AAAI 2021, 35*(6), 4838–4845.
Forecasts COVID-19 case counts using a GNN over a mobility graph and uses a meta-learning (MAML-based) transfer strategy so models trained in data-rich countries/regions can be adapted to data-scarce ones.
*Relevance:* Useful if your early-training-data-scarcity problem (COVID onset) needs addressing, and a good example of GNN-on-mobility-graph design choices.

**14. Xie, F., Zhang, Z., Li, L., Zhou, B., & Tan, Y. (2022).** EpiGNN: Exploring Spatial Transmission with Graph Neural Network for Regional Epidemic Forecasting. *arXiv:2208.11517.*
Introduces explicit "transmission risk encoding" within the GNN so learned edge weights better reflect the physical mechanics of disease spread across regions, rather than only spatial adjacency.
*Relevance:* A strong architectural reference for your Objective 2 (node-level infection-risk GNN) — the risk-encoding idea maps closely onto what your proposal calls "infection risk" prediction.

**15. Wang, L., Adiga, A., Chen, J., Sadilek, A., Venkatramanan, S., & Marathe, M. (2022).** CausalGNN: Causal-Based Graph Neural Networks for Spatio-Temporal Epidemic Forecasting. *AAAI 2022, 36*, 12191–12199.
Embeds a causal epidemiological module (approximating compartmental dynamics) alongside a GNN encoder to improve forecast interpretability and robustness.
*Relevance:* Another example — alongside STAN — of blending mechanistic epidemiological structure with a learned graph model, relevant if you want your framework to be more than a "black box" predictor.

**16. Fritz, C., Dorigatti, E., & Rügamer, D. (2022).** Combining Graph Neural Networks and Spatio-Temporal Disease Models to Predict COVID-19 Cases in Germany. *Scientific Reports, 12.* (Preprint: arXiv:2101.00661.)
Couples a GNN spatial component with a classical spatio-temporal disease (endemic-epidemic) model, evaluated at a fine regional scale in Germany.
*Relevance:* A non-US example showing the GNN + statistical-epidemiological hybrid approach at sub-national resolution — useful comparison point for your U.S. state-vs-county resolution decision.

---

## D. Broader Epidemiological Forecasting & Mobility Modelling

**17. Chang, S., Pierson, E., Koh, P. W., Gerardin, J., Redbird, B., Grusky, D., & Leskovec, J. (2021).** Mobility Network Models of COVID-19 Explain Inequities and Inform Reopening. *Nature, 589*(7840), 82–87.
Builds fine-grained, dynamic mobility networks (census block groups ↔ points of interest, billions of hourly edges) integrated into a metapopulation SEIR model; identifies a small number of "superspreader" locations and shows occupancy caps outperform blanket mobility reductions.
*Relevance:* Directly informs your Objective 1 (proximity/mobility graph construction) and Objective 3 (environmental/contextual modifiers) — a strong precedent for representing mobility as weighted, dynamic graph edges and for justifying which environmental variables matter.

**18. Nikparvar, B., Rahman, M. M., Hatami, F., & Thill, J.-C. (2021).** Spatio-Temporal Prediction of the COVID-19 Pandemic in US Counties: Modeling with a Deep LSTM Neural Network. *Scientific Reports, 11.*
A multivariate LSTM trained across many US-county time series simultaneously (including a mobility variable) to forecast cases/deaths 1–4 weeks ahead; explicitly flags graph-based spatial modelling as a natural next step.
*Relevance:* A strong non-graph deep-learning baseline at your exact target resolution (US counties) — useful for the baseline comparisons named in your methodology (Objective 2) and for framing your research gap.

**19. Rodríguez, A., Kamarthi, H., Agarwal, P., Ho, J., Patel, M., Sapre, S., & Prakash, B. A. (2024).** Machine Learning for Data-Centric Epidemic Forecasting. *Nature Machine Intelligence, 6*(10). (Preprint: "Data-Centric Epidemic Forecasting: A Survey," arXiv:2207.09370, 2022.)
A broad review of ML-based epidemic forecasting from a data-centric perspective — data sources, model families (including GNNs), uncertainty quantification, and evaluation practice.
*Relevance:* The best single survey to cite for situating your work within the wider epidemic-forecasting literature, beyond just the GNN subset.

**20. Machine Learning for Infectious Disease Risk Prediction: A Survey.** *arXiv:2308.03037.*
Surveys ML methods (including several GNN models covered above — Cola-GNN, STAN) specifically for infectious-disease *risk prediction* rather than only aggregate case forecasting.
*Relevance:* Closely matches your "risk prediction" framing (as opposed to pure forecasting) — useful for scoping how your node-level risk task differs from standard case-count forecasting.

---

## E. Anomaly Detection Methods (supports Objective 4)

**21. Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008).** Isolation Forest. *IEEE ICDM 2008*, 413–422. (Extended: *ACM TKDD, 6*(1), 2012.)
Introduces Isolation Forest — anomalies are isolated with fewer random partitions than normal points, giving a fast, distance-free anomaly score.
*Relevance:* Directly named in your proposal's Objective 4 (anomaly detection layer) as one of the two candidate methods.

**22. A comprehensive survey on autoencoder-based reconstruction-error anomaly detection** (see e.g. Pang, G., Shen, C., Cao, L., & Van Den Hengel, A. (2021). Deep Learning for Anomaly Detection: A Review. *ACM Computing Surveys, 54*(2), 38:1–38:38).
Reviews deep anomaly-detection methods, including autoencoder reconstruction-error approaches: an autoencoder is trained on "normal" patterns, and unusually high reconstruction error on new data flags anomalies.
*Relevance:* Backs the "reconstruction-based Autoencoder" option named alongside Isolation Forest in your Objective 4, and gives you the broader design-choice landscape (thresholding, contamination rate, etc.).

**23. Ma, X., Wu, J., Xue, S., Yang, J., Zhou, C., Sheng, Q. Z., Xiong, H., & Akoglu, L. (2021).** A Comprehensive Survey on Graph Anomaly Detection with Deep Learning. *IEEE Transactions on Knowledge and Data Engineering, 35*(12), 12012–12038.
Surveys anomaly detection specifically on graph-structured data (anomalous nodes, edges, or subgraphs), including graph-autoencoder reconstruction approaches.
*Relevance:* Bridges sections A–D and E — if you later want anomaly detection to operate on the graph structure itself (not just the predicted risk time series), this is the reference to build from.

---

## Notes on the research gap (for your Month 1 "research gap" deliverable)

Based on this initial pass, a few candidate gaps stand out that your thesis could stake out — worth digging into further as you read the full papers rather than treating these as settled:

- **Kapoor et al. (2020)**, **Gao et al. / STAN (2021)**, and **Xie et al. / EpiGNN (2022)** are the closest existing systems to yours, but none of them pair the GNN risk/forecasting output with a *downstream, dedicated anomaly-detection module* for early-warning lead time — they forecast case counts/risk but don't explicitly measure "how much earlier did we flag this than a rolling-average baseline," which is your Objective 4 and one of your core research questions.
- Most GNN epidemic papers (Cola-GNN, STAN, EpiGNN, CausalGNN) use **case-count or ILI time series as the primary signal**, with environmental/contextual variables treated inconsistently across papers and rarely isolated via a controlled **ablation study** (graph vs. no-graph, with/without environmental features) — this is exactly your Objective 3 structure and could be a genuine point of novelty.
- Mobility-graph construction is well studied for the *general* case (Chang et al. 2021, Kapoor et al. 2020) but less so combined explicitly with an **anomaly-detection layer for outbreak-cluster identification** — most of the anomaly-detection literature (Section E) is domain-general, not epidemic-specific, suggesting room to adapt it purpose-built for spatiotemporal risk trajectories.

Once you've read through Sections A–D in more depth, it's worth checking whether any 2023–2026 papers (beyond this list's cutoff) have already closed one of these gaps — happy to run another search pass once you've narrowed which gap you want to pursue.
