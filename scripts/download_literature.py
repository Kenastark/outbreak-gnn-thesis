#!/usr/bin/env python3
"""
Downloads all 23 papers from the Month 1 literature review into an organized
folder structure (by category), using open-access links (arXiv, PMC, author
pages, institutional repositories, AAAI proceedings).

USAGE:
    pip install requests
    python download_literature.py

Run this on your own machine (not in a sandboxed environment) since it needs
normal internet access to arxiv.org, aaai.org, ncbi.nlm.nih.gov, etc.

A few sources (marked LANDING_PAGE below) don't have a stable direct-PDF URL
because the host puts a click-through page in front of the file (PMC, one
AAAI paper). For those, the script will open/print the URL for you to save
manually with your browser's "Download PDF" button — takes 5 seconds each.
"""

import os
import time
import webbrowser
import urllib.request

# ---------------------------------------------------------------------------
# Paper list: (filename, folder, url, is_direct_pdf)
# ---------------------------------------------------------------------------
PAPERS = [
    # --- A. Foundational GNN Architectures ---
    ("01_Kipf_Welling_2017_GCN.pdf", "A_Foundational_GNN",
     "https://arxiv.org/pdf/1609.02907", True),
    ("02_Velickovic_2018_GAT.pdf", "A_Foundational_GNN",
     "https://arxiv.org/pdf/1710.10903", True),
    ("03_Hamilton_2017_GraphSAGE.pdf", "A_Foundational_GNN",
     "https://arxiv.org/pdf/1706.02216", True),
    ("04_Wu_2021_GNN_Survey.pdf", "A_Foundational_GNN",
     "https://research-repository.griffith.edu.au/server/api/core/bitstreams/"
     "7023780a-73fc-4eb2-9130-454761377669/content", True),

    # --- B. Spatiotemporal / Dynamic GNNs ---
    ("05_Li_2018_DCRNN.pdf", "B_Spatiotemporal_GNN",
     "https://arxiv.org/pdf/1707.01926", True),
    ("06_Yu_2018_STGCN.pdf", "B_Spatiotemporal_GNN",
     "https://arxiv.org/pdf/1709.04875", True),
    ("07_Rossi_2020_TGN.pdf", "B_Spatiotemporal_GNN",
     "https://arxiv.org/pdf/2006.10637", True),
    ("08_AlSahili_Awad_2023_STGNN_Survey.pdf", "B_Spatiotemporal_GNN",
     "https://arxiv.org/pdf/2301.10569", True),
    ("09_Jin_2023_STGNN_Urban_Survey.pdf", "B_Spatiotemporal_GNN",
     "https://arxiv.org/pdf/2303.14483", True),

    # --- C. GNN-Based Epidemic & Pandemic Forecasting ---
    ("10_Kapoor_2020_COVID_STGNN_Google.pdf", "C_GNN_Epidemic_Forecasting",
     "https://arxiv.org/pdf/2007.03113", True),
    ("11_Deng_2020_ColaGNN.pdf", "C_GNN_Epidemic_Forecasting",
     "https://yue-ning.github.io/docs/CIKM20-colagnn.pdf", True),
    ("12_Gao_2021_STAN.pdf", "C_GNN_Epidemic_Forecasting",
     "https://pmc.ncbi.nlm.nih.gov/articles/PMC7743072/", False),  # LANDING_PAGE
    ("13_Panagopoulos_2021_TransferGNN.pdf", "C_GNN_Epidemic_Forecasting",
     "https://ojs.aaai.org/index.php/AAAI/article/download/16616/16423", True),
    ("14_Xie_2022_EpiGNN.pdf", "C_GNN_Epidemic_Forecasting",
     "https://arxiv.org/pdf/2208.11517", True),
    ("15_Wang_2022_CausalGNN.pdf", "C_GNN_Epidemic_Forecasting",
     "https://ojs.aaai.org/index.php/AAAI/article/view/21479", False),  # LANDING_PAGE
    ("16_Fritz_2022_GNN_Germany.pdf", "C_GNN_Epidemic_Forecasting",
     "https://arxiv.org/pdf/2101.00661", True),

    # --- D. Broader Epidemiological Forecasting & Mobility Modelling ---
    ("17_Chang_2021_Mobility_Networks_Nature.pdf", "D_Epidemiological_Forecasting",
     "https://www-cs.stanford.edu/~jure/pubs/covid-nature20.pdf", True),
    ("18_Nikparvar_2021_LSTM_US_Counties.pdf", "D_Epidemiological_Forecasting",
     "https://pmc.ncbi.nlm.nih.gov/articles/PMC8571358/", False),  # LANDING_PAGE
    ("19_Rodriguez_2022_DataCentric_Epidemic_Survey.pdf", "D_Epidemiological_Forecasting",
     "https://arxiv.org/pdf/2207.09370", True),
    ("20_MLInfectiousDiseaseRisk_Survey.pdf", "D_Epidemiological_Forecasting",
     "https://arxiv.org/pdf/2308.03037", True),

    # --- E. Anomaly Detection Methods ---
    ("21_Liu_2008_IsolationForest.pdf", "E_Anomaly_Detection",
     "https://www.lamda.nju.edu.cn/publication/icdm08b.pdf", True),
    ("22_Pang_2021_DeepAnomalyDetection_Review.pdf", "E_Anomaly_Detection",
     "https://arxiv.org/pdf/2007.02500", True),
    ("23_Ma_2021_GraphAnomalyDetection_Survey.pdf", "E_Anomaly_Detection",
     "https://arxiv.org/pdf/2106.07178", True),
]

OUTPUT_ROOT = "Thesis_Literature_Month1"
HEADERS = {"User-Agent": "Mozilla/5.0 (research download script)"}


def download(url, dest_path):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as resp, open(dest_path, "wb") as f:
        f.write(resp.read())


def main():
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    manual_needed = []

    for filename, folder, url, is_direct_pdf in PAPERS:
        folder_path = os.path.join(OUTPUT_ROOT, folder)
        os.makedirs(folder_path, exist_ok=True)
        dest_path = os.path.join(folder_path, filename)

        if not is_direct_pdf:
            manual_needed.append((filename, folder, url))
            print(f"[MANUAL] {filename} -> open {url} and click 'Download PDF'")
            continue

        if os.path.exists(dest_path):
            print(f"[SKIP]   {filename} already downloaded")
            continue

        try:
            print(f"[GET]    {filename} ...")
            download(url, dest_path)
            time.sleep(1)  # be polite to servers
        except Exception as e:
            print(f"[FAIL]   {filename}: {e}")
            manual_needed.append((filename, folder, url))

    print("\nDone. Files saved under ./" + OUTPUT_ROOT)

    if manual_needed:
        print("\nA few sources sit behind a landing page and need one manual click each:")
        for filename, folder, url in manual_needed:
            print(f"  - {folder}/{filename}\n      {url}")
        # Uncomment the next two lines to auto-open these in your browser:
        # for _, _, url in manual_needed:
        #     webbrowser.open(url)


if __name__ == "__main__":
    main()
