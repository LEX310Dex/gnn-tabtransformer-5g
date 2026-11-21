"""Flask API for the interactive 5G signal map.

Serves the KPI model (models/gnn_kpi.pt): it predicts RSRP from a location's other radio
KPIs plus graph context. RSRP itself is never a model input.

  /                              Leaflet front end (demo/index.html)
  /data/processed/<file>         processed CSV used by the map's point layer
  /api/map_data                  all measured points
  /api/predict_trained/<idx>     actual vs predicted for a measured point
  /api/predict_free   (POST)     prediction at any lat/lon via a virtual graph node
  /api/stats                     test-split metrics in dBm
"""
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))
from model import build_model, kpi_features  # noqa: E402

app = Flask(__name__)
CORS(app)
K = 10


def rsrp_to_quality(rsrp_dbm):
    """3GPP-style RSRP bands used to define the four quality classes."""
    if rsrp_dbm >= -80:
        return "Excellent"
    if rsrp_dbm >= -90:
        return "Good"
    if rsrp_dbm >= -100:
        return "Fair"
    return "Poor"


class Predictor:
    def __init__(self):
        g = torch.load("data/processed/graph_data.pt", weights_only=False)
        self.g = g
        self.cont, self.cat = kpi_features(g["x"])
        self.edge_index = g["edge_index"]
        self.model = build_model(self.cont.shape[1], self.cat)
        self.model.load_state_dict(torch.load("models/gnn_kpi.pt", weights_only=True))
        self.model.eval()

        with open("data/processed/scaler.pkl", "rb") as f:
            self.scaler = pickle.load(f)
        with open("data/processed/label_encoders.pkl", "rb") as f:
            self.encoders = pickle.load(f)
        # Scaler column order (preprocess.py): RSRP first, distance_from_ref last.
        self.rsrp_mean, self.rsrp_std = float(self.scaler.mean_[0]), float(self.scaler.scale_[0])
        self.dist_mean, self.dist_std = float(self.scaler.mean_[-1]), float(self.scaler.scale_[-1])

        self.df = pd.read_csv("data/processed/processed_5g_data.csv")
        self.coords = self.df[["Latitude", "Longitude"]].values
        self.spatial_index = NearestNeighbors(n_neighbors=K).fit(self.coords)
        self.ref_lat, self.ref_lon = self.df["Latitude"].iloc[0], self.df["Longitude"].iloc[0]
        self.cat_dims = [e.num_embeddings for e in self.model.tabtransformer.category_embeddings]

        with torch.no_grad():
            self.reg_pred, logits = self.model(self._graph_x(self.cont, self.cat), self.edge_index, self.cont, self.cat)
            self.confidence = torch.softmax(logits, 1).max(1)[0]
            self.gnn_emb = self.model.gnn(self._graph_x(self.cont, self.cat), self.edge_index)
        print(f"Loaded KPI model; {len(self.df):,} measured points indexed")

    @staticmethod
    def _graph_x(cont, cat):
        return torch.cat([cont, cat.float()], 1)

    def dbm(self, normalized):
        return normalized * self.rsrp_std + self.rsrp_mean

    def _encode(self, column, value, slot):
        try:
            code = int(self.encoders[column].transform([str(value)])[0])
        except (KeyError, ValueError):
            code = 0
        return min(code, self.cat_dims[slot] - 1)

    def new_point(self, lat, lon, cell_id, mobility):
        """Features for an unmeasured location: inverse-distance-weighted neighbour KPIs."""
        dist, idx = self.spatial_index.kneighbors([[lat, lon]], n_neighbors=K)
        w = 1 / (dist[0] + 1e-9)
        w = torch.tensor(w / w.sum(), dtype=torch.float).view(-1, 1)
        cont = (self.cont[idx[0]] * w).sum(0, keepdim=True)
        raw_km = np.sqrt((lat - self.ref_lat) ** 2 + (lon - self.ref_lon) ** 2) * 111
        cont[0, -1] = (raw_km - self.dist_mean) / self.dist_std          # exact distance feature
        cat = torch.tensor([[self._encode("CellID", cell_id, 0),
                             self._encode("NetworkMode", "5G", 1),
                             self._encode("mobility_type", mobility, 2)]])
        return cont, cat, idx[0], dist[0], w

    def _result(self, method, normalized, logits, nearest_deg):
        rsrp_dbm = self.dbm(normalized)
        return {"method": method, "rsrp": normalized, "rsrp_dbm": rsrp_dbm, "quality": rsrp_to_quality(rsrp_dbm),
                "confidence": float(torch.softmax(logits, -1).max()), "neighbors_used": K,
                "nearest_distance": float(nearest_deg * 1000)}

    def predict_gnn(self, lat, lon, cell_id="11", mobility="Static"):
        """Insert the location as a virtual node linked to its k nearest measurements."""
        cont, cat, idx, dist, _ = self.new_point(lat, lon, cell_id, mobility)
        n = self.cont.shape[0]
        cont_x, cat_x = torch.cat([self.cont, cont]), torch.cat([self.cat, cat])
        links = torch.tensor([[n, int(j)] for j in idx] + [[int(j), n] for j in idx]).t()
        with torch.no_grad():
            r, lg = self.model(self._graph_x(cont_x, cat_x), torch.cat([self.edge_index, links], 1), cont_x, cat_x)
        return self._result("GNN Inference", float(r[n]), lg[n], dist[0])

    def predict_attention(self, lat, lon, cell_id="11", mobility="Static"):
        """Distance-weighted aggregation of neighbour GNN embeddings + the point's own TabTransformer embedding."""
        cont, cat, idx, dist, w = self.new_point(lat, lon, cell_id, mobility)
        with torch.no_grad():
            spatial = (self.gnn_emb[idx] * w).sum(0, keepdim=True)
            fused = self.model.fusion(torch.cat([spatial, self.model.tabtransformer(cont, cat)], -1))
            r, lg = self.model.regression_head(fused), self.model.classification_head(fused)
        return self._result("Graph Attention", float(r), lg[0], dist[0])

    def predict_ensemble(self, lat, lon, cell_id="11", mobility="Static"):
        a, b = self.predict_gnn(lat, lon, cell_id, mobility), self.predict_attention(lat, lon, cell_id, mobility)
        wa, wb = a["confidence"], b["confidence"]
        normalized = (a["rsrp"] * wa + b["rsrp"] * wb) / (wa + wb)
        rsrp_dbm = self.dbm(normalized)
        return {"method": "Ensemble (GNN + Attention)", "rsrp": normalized, "rsrp_dbm": rsrp_dbm,
                "quality": rsrp_to_quality(rsrp_dbm), "confidence": (wa + wb) / 2, "method1": a, "method2": b,
                "neighbors_used": K, "nearest_distance": a["nearest_distance"]}

    def trained_point(self, idx):
        row = self.df.iloc[idx]
        pred_norm, actual_norm = float(self.reg_pred[idx]), float(row["RSRP"])
        pred_dbm, actual_dbm = self.dbm(pred_norm), self.dbm(actual_norm)
        quality = str(row["signal_quality"]) if pd.notna(row.get("signal_quality")) else rsrp_to_quality(actual_dbm)
        return {
            "location": {"latitude": float(row["Latitude"]), "longitude": float(row["Longitude"]),
                         "cell_id": str(row["CellID"]), "mobility": row.get("mobility_type", "Unknown")},
            "actual": {"rsrp": actual_norm, "rsrp_dbm": actual_dbm, "quality": quality,
                       "rsrq": float(row["RSRQ"]) if pd.notna(row.get("RSRQ")) else None,
                       "snr": float(row["SNR"]) if pd.notna(row.get("SNR")) else None},
            "predicted": {"rsrp": pred_norm, "rsrp_dbm": pred_dbm, "quality": rsrp_to_quality(pred_dbm),
                          "confidence": float(self.confidence[idx])},
            "error": abs(actual_dbm - pred_dbm),
            "method": "GNN + TabTransformer (KPI model)",
        }

    def points(self):
        return [{"idx": int(i), "lat": float(r.Latitude), "lon": float(r.Longitude), "quality": str(r.signal_quality)}
                for i, r in self.df[["Latitude", "Longitude", "signal_quality"]].iterrows()]

    def stats(self):
        te = self.g["test_mask"].numpy()
        true_dbm = self.dbm(self.g["y_regression"].numpy().ravel()[te])
        pred_dbm = self.dbm(self.reg_pred.numpy().ravel()[te])
        acc = np.mean([rsrp_to_quality(a) == rsrp_to_quality(b) for a, b in zip(true_dbm, pred_dbm)])
        return {"total_points": len(self.df), "test_samples": int(te.sum()),
                "mae": float(np.mean(np.abs(true_dbm - pred_dbm))),
                "rmse": float(np.sqrt(np.mean((true_dbm - pred_dbm) ** 2))), "accuracy": float(acc)}


predictor = Predictor()


@app.route("/")
def index():
    return send_from_directory(app.root_path, "index.html")


@app.route("/data/processed/<path:filename>")
def processed_data(filename):
    return send_from_directory(ROOT / "data" / "processed", filename)


@app.route("/api/map_data")
def map_data():
    return jsonify(predictor.points())


@app.route("/api/predict_trained/<int:idx>")
def predict_trained(idx):
    try:
        return jsonify(predictor.trained_point(idx))
    except Exception as e:  # noqa: BLE001 - surface errors to the UI
        return jsonify({"error": str(e)}), 500


@app.route("/api/predict_free", methods=["POST"])
def predict_free():
    try:
        data = request.json
        lat, lon = float(data["lat"]), float(data["lon"])
        cell_id, mobility = data.get("cell_id", "11"), data.get("mobility", "Static")
        method = data.get("method", "ensemble")
        fn = {"gnn": predictor.predict_gnn, "attention": predictor.predict_attention}.get(method, predictor.predict_ensemble)
        result = fn(lat, lon, cell_id, mobility)
        result["location"] = {"latitude": lat, "longitude": lon, "cell_id": cell_id, "mobility": mobility}
        return jsonify(result)
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": str(e)}), 500


@app.route("/api/stats")
def stats():
    return jsonify(predictor.stats())


if __name__ == "__main__":
    print("5G signal map → http://localhost:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
