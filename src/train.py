"""Train and evaluate the GNN + TabTransformer hybrid.

The target (RSRP) is never a model input. Two task settings:

  kpi      predict RSRP from a location's OTHER radio KPIs (RSRQ, SNR, RSSI, CQI, bitrates,
           speed) plus graph context
  spatial  predict RSRP at a location from its NEIGHBOURS' measurements only: the node's own
           radio KPIs are hidden, and an observed-RSRP channel carries RSRP for training nodes
           only (masked-label training), never for validation or test nodes

Usage:
  python src/train.py kpi|spatial            # train, then evaluate on the test split
  python src/train.py kpi|spatial --eval     # evaluate the shipped checkpoint
Writes models/gnn_<variant>.pt and results/<variant>.json.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))
from model import build_model, kpi_features, spatial_features  # noqa: E402

variant = sys.argv[1] if len(sys.argv) > 1 else ""
if variant not in ("kpi", "spatial"):
    raise SystemExit(__doc__)
eval_only = "--eval" in sys.argv
torch.manual_seed(42); np.random.seed(42)

g = torch.load("data/processed/graph_data.pt", weights_only=False)
x, ei = g["x"], g["edge_index"]
y, yc = g["y_regression"], g["y_classification"]
tr, va, te = g["train_mask"], g["val_mask"], g["test_mask"]


def features(observed):
    return kpi_features(x) if variant == "kpi" else spatial_features(x, y, observed)


cont0, cat = features(tr)
model = build_model(cont0.shape[1], cat)
ckpt = Path(f"models/gnn_{variant}.pt")


def forward(observed):
    cont, cat_ = features(observed)
    return model(torch.cat([cont, cat_.float()], 1), ei, cont, cat_)


def evaluate(mask):
    model.eval()
    with torch.no_grad():
        r, lg = forward(tr)                          # only TRAIN-node RSRP is ever observed
    yt, yp = y[mask].numpy().ravel(), r[mask].numpy().ravel()
    ct, cp = yc[mask].numpy(), lg[mask].argmax(1).numpy()
    loss = F.mse_loss(r[mask], y[mask]).item() + 0.5 * F.cross_entropy(lg[mask], yc[mask]).item()
    return {"loss": loss, "r2": r2_score(yt, yp), "mae": mean_absolute_error(yt, yp),
            "rmse": np.sqrt(mean_squared_error(yt, yp)), "accuracy": accuracy_score(ct, cp),
            "f1_weighted": f1_score(ct, cp, average="weighted")}


epoch = 0
if not eval_only:
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5)
    best, wait, t0 = float("inf"), 0, time.time()
    for epoch in range(1, 201):
        model.train()
        if variant == "spatial":                     # hide 30% of training RSRP and learn to infer it
            hide = tr & (torch.rand(len(tr)) < 0.3)
            observed, target = tr & ~hide, hide
        else:
            observed, target = tr, tr
        r, lg = forward(observed)
        loss = F.mse_loss(r[target], y[target]) + 0.5 * F.cross_entropy(lg[target], yc[target])
        opt.zero_grad(); loss.backward(); opt.step()
        v = evaluate(va); sched.step(v["loss"])
        if v["loss"] < best:
            best, wait = v["loss"], 0
            torch.save(model.state_dict(), ckpt)
        else:
            wait += 1
        if epoch % 20 == 0:
            print(f"[{variant}] epoch {epoch:3d}  val R2={v['r2']:.3f}  acc={v['accuracy']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        if wait >= 25:
            break

model.load_state_dict(torch.load(ckpt, weights_only=True))
res = {k: round(float(v), 4) for k, v in evaluate(te).items()}
res.update(variant=variant, parameters=sum(p.numel() for p in model.parameters()), test_nodes=int(te.sum()))
if epoch:
    res["epochs"] = epoch
print(json.dumps(res, indent=2))
Path("results").mkdir(exist_ok=True)
Path(f"results/{variant}.json").write_text(json.dumps(res, indent=2) + "\n")
