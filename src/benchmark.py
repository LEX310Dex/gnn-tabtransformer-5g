"""Benchmark every model on the same held-out test split and plot the comparison.

Rows:
  kpi        models/gnn_kpi.pt: other radio KPIs + graph context (RSRP is never an input)
  spatial    models/gnn_spatial.pt: neighbours' RSRP only
  idw        inverse-distance-weighted average of the 10 nearest TRAINING measurements (no ML)

Writes results/benchmark.json and results/benchmark.png.
Usage: python src/benchmark.py   (uses the shipped checkpoints, or retrain first with src/train.py)
"""
import json, os, pickle, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score, mean_absolute_error, accuracy_score
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)

g = torch.load("data/processed/graph_data.pt", weights_only=False)
scaler = pickle.load(open("data/processed/scaler.pkl", "rb"))
STD, MEAN = float(scaler.scale_[0]), float(scaler.mean_[0])     # RSRP is the first scaled column
y = g["y_regression"].numpy().ravel()
tr, te = g["train_mask"].numpy(), g["test_mask"].numpy()
quality = lambda v: np.digitize(v * STD + MEAN, [-100, -90, -80])  # Poor / Fair / Good / Excellent

rows = []
# GNN + TabTransformer variants (re-evaluated by train.py so the protocol is identical)
for v, label in [("kpi", "GNN + TabTransformer\nKPIs → RSRP"), ("spatial", "GNN + TabTransformer\nspatial only")]:
    subprocess.run([sys.executable, "src/train.py", v, "--eval"], check=True, stdout=subprocess.DEVNULL)
    res = json.loads(Path(f"results/{v}.json").read_text())
    rows.append({"model": v, "label": label, "r2": res["r2"], "mae_db": round(res["mae"] * STD, 2), "accuracy": res["accuracy"]})

# Inverse-distance interpolation baseline
coords = pd.read_csv("data/processed/processed_5g_data.csv", usecols=["Latitude", "Longitude"]).values
d, idx = NearestNeighbors(n_neighbors=10).fit(coords[tr]).kneighbors(coords[te])
w = 1 / (d + 1e-9); w /= w.sum(1, keepdims=True)
idw = (y[tr][idx] * w).sum(1)
rows.append({"model": "idw", "label": "Inverse-distance\ninterpolation (k=10)", "r2": round(float(r2_score(y[te], idw)), 4),
             "mae_db": round(float(mean_absolute_error(y[te], idw) * STD), 2),
             "accuracy": round(float(accuracy_score(quality(y[te]), quality(idw))), 4)})

Path("results/benchmark.json").write_text(json.dumps({"test_nodes": int(te.sum()), "rsrp_std_db": round(STD, 2), "rows": rows}, indent=2) + "\n")
for r_ in rows:
    print(f"{r_['model']:8s} R2={r_['r2']:.3f}  MAE={r_['mae_db']:.2f} dB  acc={r_['accuracy']:.3f}")

# ---- figure ----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = [next(r_ for r_ in rows if r_["model"] == k) for k in ["kpi", "idw", "spatial"]]
bg, fg, muted, accent, mid = "#0f172a", "#e2e8f0", "#94a3b8", "#fbbf24", "#38bdf8"
colors = [accent, muted, mid]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), facecolor=bg)
metrics = [("r2", "R² (higher is better)", "{:.3f}"), ("mae_db", "MAE in dB (lower is better)", "{:.2f}"), ("accuracy", "Quality-class accuracy", "{:.1%}")]
for ax, (key, title, fmt) in zip(axes, metrics):
    vals = [r_[key] for r_ in R]
    bars = ax.barh(range(len(R)), vals, color=colors, height=0.62)
    for b, v_ in zip(bars, vals):
        ax.text(b.get_width(), b.get_y() + b.get_height() / 2, "  " + fmt.format(v_), va="center", color=fg, fontsize=11, fontweight="bold")
    ax.set_yticks(range(len(R)), [r_["label"] for r_ in R] if key == "r2" else [""] * len(R), color=fg)
    ax.invert_yaxis(); ax.set_title(title, color=fg, fontsize=12, pad=12, loc="left")
    ax.set_facecolor(bg); ax.tick_params(colors=muted, length=0); ax.set_xlim(0, max(vals) * 1.28)
    for s in ax.spines.values(): s.set_visible(False)
    ax.grid(axis="x", color="#1e293b"); ax.set_axisbelow(True)
fig.suptitle(f"RSRP prediction on {int(te.sum()):,} held-out 5G measurements", color=fg, fontsize=13, x=0.01, ha="left", y=0.99)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig("results/benchmark.png", dpi=150, facecolor=bg)
print("saved results/benchmark.png")
