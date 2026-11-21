<div align="center">

# 5G Signal Quality with Graph Neural Networks

**A hybrid GCN + TabTransformer that predicts 5G signal strength (RSRP) and signal quality from 38,610 real-world measurements, with an interactive map demo and a reproducible benchmark.**

![Python](https://img.shields.io/badge/Python-3.12-0f172a?logo=python&logoColor=fbbf24)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5-0f172a?logo=pytorch&logoColor=EE4C2C)
![PyG](https://img.shields.io/badge/PyTorch%20Geometric-2.7-0f172a?logo=pyg&logoColor=3C2179)
![Flask](https://img.shields.io/badge/Flask-API-0f172a?logo=flask&logoColor=white)
![Leaflet](https://img.shields.io/badge/Leaflet-map%20demo-0f172a?logo=leaflet&logoColor=199900)
![License](https://img.shields.io/badge/code-MIT-0f172a)
[![Reproduce results](https://github.com/LEX310Dex/gnn-tabtransformer-5g/actions/workflows/reproduce.yml/badge.svg)](https://github.com/LEX310Dex/gnn-tabtransformer-5g/actions/workflows/reproduce.yml)

<img src="docs/demo-predict.jpg" alt="Interactive map of Cork with 38,610 colour-coded 5G measurements and a GNN prediction panel for a clicked location" width="100%">

</div>

---

## Overview

Mobile operators measure signal quality only where test devices go. This project models a city's 5G measurements as a **graph**, so a network can learn from the measurements around a location, not just from the location itself.

- **Data:** 38,610 production 5G measurements from Cork, Ireland (static and driving traces), with RSRP, RSRQ, SNR, RSSI, CQI, throughput, speed and serving cell.
- **Graph:** every measurement is a node, linked to its 10 nearest spatial neighbours (386,100 edges).
- **Model:** a 3-layer GCN encodes spatial context, and a TabTransformer encodes per-measurement features. The two are fused and feed two heads: **RSRP regression** and **4-class quality** (Poor / Fair / Good / Excellent).
- **Demo:** a Flask + Leaflet app. Click any measured point to compare prediction with ground truth, or click anywhere on the map to predict an unmeasured location.

## Results

All models are evaluated on the same held-out split of **5,792 measurements**. RSRP, the target, is **never a model input**. Reproduce with `python src/benchmark.py`; CI re-checks these numbers on every push.

<img src="results/benchmark.png" alt="Benchmark: R², MAE and quality accuracy for the GNN + TabTransformer KPI model, inverse-distance interpolation and the spatial-only GNN" width="100%">

| Model | Inputs | R² | MAE | Quality accuracy |
|---|---|---|---|---|
| **GNN + TabTransformer: KPIs → RSRP** | location's other radio KPIs + graph context | **0.906** | **2.49 dB** | **81.1 %** |
| Inverse-distance interpolation *(baseline, no ML)* | 10 nearest measurements' RSRP | 0.882 | 3.05 dB | 64.5 % |
| GNN + TabTransformer: spatial only | neighbours' RSRP only (masked-label training) | 0.817 | 3.71 dB | 65.8 % |

**Takeaways:**
- From a location's other radio measurements (RSRQ, SNR, RSSI, CQI, throughput), the hybrid predicts RSRP within **2.5 dB** and the quality class correctly **81 %** of the time. It beats non-learned spatial interpolation on every metric.
- From neighbouring measurements alone, the GNN does **not yet** beat inverse-distance interpolation. Purely spatial prediction is the open problem; see [Next steps](#next-steps).

## Architecture

```mermaid
flowchart LR
    A[38,610 measurements] --> B[KNN graph<br/>k = 10, 386,100 edges]
    A --> C[Per-node features<br/>continuous + categorical]
    B --> D[GCN encoder<br/>3 layers · 64 → 32]
    C --> E[TabTransformer<br/>3 layers · 4 heads · d = 64]
    D --> F[Fusion MLP<br/>96 → 128 → 64]
    E --> F
    F --> G[RSRP regression]
    F --> H[Quality class<br/>4-way]
```

About 135 k parameters. Training uses a joint loss (MSE + 0.5 × cross-entropy) with Adam, ReduceLROnPlateau and early stopping on validation loss. In the spatial setting, 30 % of training-node RSRP values are hidden each epoch, so the model learns to infer them from the graph.

<details>
<summary><b>Graph view</b> (5 % node sample, coloured by quality)</summary>
<br>
<img src="docs/graph_visualization.jpg" alt="Force-directed view of a sample of the KNN measurement graph coloured by signal quality" width="80%">
</details>

## Interactive demo

<img src="docs/demo-map.jpg" alt="Demo map with measurement routes across Cork coloured by signal quality and the model's test metrics" width="100%">

```bash
python demo/server.py        # → http://localhost:5000
```

The demo serves the KPI model (`models/gnn_kpi.pt`), and its stats panel shows that model's test-set metrics.

- **Trained points:** click a coloured marker to compare actual and predicted RSRP and quality.
- **Free click:** click anywhere. The location joins the graph as a virtual node linked to its 10 nearest measurements, with their inverse-distance-weighted KPIs as features. Three methods are available: GNN inference, graph-attention aggregation, or their confidence-weighted ensemble.

## Quickstart

```bash
git clone https://github.com/LEX310Dex/gnn-tabtransformer-5g.git
cd gnn-tabtransformer-5g
pip install -r requirements.txt      # install PyTorch for your platform first

python src/benchmark.py              # reproduce the results table + chart
python demo/server.py                # run the map demo
```

Rebuild everything from the raw dataset:

```bash
python src/preprocess.py <path>/5G-production-dataset   # clean, engineer, encode, scale
python src/build_graph.py                               # KNN graph + visualisation
python src/train.py kpi                                 # KPIs → RSRP
python src/train.py spatial                             # neighbours only
python src/benchmark.py                                 # compare against interpolation
```

## Project structure

```text
.
├── src/
│   ├── preprocess.py     # raw CSVs → cleaned, encoded, normalised dataset
│   ├── build_graph.py    # spatial KNN graph, train/val/test masks, graph plot
│   ├── model.py          # GCN encoder, TabTransformer, fusion, dual heads, feature sets
│   ├── train.py          # training + test evaluation (kpi | spatial)
│   └── benchmark.py      # models + interpolation baseline → results/benchmark.*
├── demo/
│   ├── server.py         # Flask API: map data, trained/free-click prediction, stats
│   └── index.html        # Leaflet front end
├── models/               # gnn_kpi.pt, gnn_spatial.pt
├── data/processed/       # processed CSV, graph tensor, scaler, label encoders
├── results/              # benchmark.png/json, kpi.json, spatial.json
└── docs/                 # README imagery
```

## Data

Measurements come from the public 5G production dataset by **Raca, Leahy, Sreenan and Quinlan**, *"Beyond Throughput, The Next Generation: a 5G Dataset with Channel and Context Metrics"*, ACM MMSys 2020 ([uccmisl/5Gdataset](https://github.com/uccmisl/5Gdataset)). `data/processed/` holds this project's cleaned and engineered version:
- out-of-range RSRP/RSRQ removed
- median imputation
- quality labels
- encoded categories
- standardised features

## Next steps

- **Spatially blocked evaluation:** random splits let test points sit metres from training points. Blocked folds would measure true extrapolation.
- **Inductive graph inference:** score test nodes on a graph built only from training nodes, instead of transductive message passing.
- **Beat the interpolation baseline spatially:** add edge-distance weighting (GAT / edge features), cell geometry, and kriging-style uncertainty.

## License

Code is MIT, see [LICENSE](LICENSE). Please cite the dataset authors (above) when using the data.

<div align="center">
<br>

**Walid Slimani** · AI / ML engineer & AI PhD researcher, ELTE Budapest
[Portfolio](https://walid-slimani.vercel.app) · [LinkedIn](https://www.linkedin.com/in/walidslimani310)

</div>
