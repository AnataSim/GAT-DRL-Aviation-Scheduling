"""
graph_builder.py – Weighted Conflict Graph Builder
====================================================
Converts a disrupted flight schedule into a PyTorch Geometric Data object.
  Nodes (V) : Each flight leg with normalised feature vector
  Edges (E) : Connections by (a) sequential fleet rotation, (b) shared gate
              overlap, (c) runway slot overlap
  Weights(W): Delay-transmission risk based on time slack / buffer
"""

import os, json
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR = os.path.join(ROOT, "data", "processed")


# ── helpers ──────────────────────────────────────────────────────────────
def _encode_airport(apt, airport_list):
    return airport_list.index(apt) / max(len(airport_list)-1, 1)

def _normalise(x, lo, hi):
    if hi == lo:
        return 0.0
    return (x - lo) / (hi - lo)


# ═══════════════════════════════════════════════════════════════════════════
# Build Weighted Conflict Graph  G = (V, E, W)
# ═══════════════════════════════════════════════════════════════════════════
def build_conflict_graph(df: pd.DataFrame) -> Data:
    """
    Parameters
    ----------
    df : DataFrame with columns from data_ingestion (enriched + disrupted).

    Returns
    -------
    torch_geometric.data.Data with:
      x            – [N, F] node feature matrix
      edge_index   – [2, M] edge connectivity
      edge_attr    – [M, 1] edge risk weights
      flight_ids   – original flight_id list
      schedule_df  – the dataframe copy (for env to use)
    """
    df = df.sort_values("flight_id").reset_index(drop=True)
    N = len(df)
    airport_list = sorted(set(df["origin"]) | set(df["destination"]))

    # ── load fleet list for encoding ─────────────────────────────────────
    fleet_list = sorted(df["tail_number"].unique().tolist())

    # ── time range for normalisation ─────────────────────────────────────
    t_min = df["scheduled_departure"].min()
    t_max = df["scheduled_arrival"].max()
    delay_max = max(df["total_delay"].max(), 1)
    buf_max = max(df["buffer_minutes"].max(), 1)
    pax_max = max(df["passengers"].max(), 1)

    # ── node features (F=9) ──────────────────────────────────────────────
    features = []
    for _, row in df.iterrows():
        f = [
            fleet_list.index(row["tail_number"]) / max(len(fleet_list)-1,1),
            _encode_airport(row["origin"], airport_list),
            _encode_airport(row["destination"], airport_list),
            _normalise(row["scheduled_departure"], t_min, t_max),
            _normalise(row["scheduled_arrival"], t_min, t_max),
            1.0 if row["primary_delay"] > 0 else 0.0,
            _normalise(row["total_delay"], 0, delay_max),
            _normalise(row["buffer_minutes"], 0, buf_max),
            row["passengers"] / pax_max,
        ]
        features.append(f)

    x = torch.tensor(features, dtype=torch.float32)

    # ── edge construction ────────────────────────────────────────────────
    src_list, dst_list, weights = [], [], []

    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            ri, rj = df.iloc[i], df.iloc[j]
            connected = False
            risk = 0.0

            # (a) Same fleet, sequential rotation
            if ri["tail_number"] == rj["tail_number"]:
                if rj["scheduled_departure"] >= ri["scheduled_arrival"]:
                    slack = rj["scheduled_departure"] - ri["actual_arrival"] - ri["turnaround_time"]
                    risk = max(0, 1.0 - slack / 60.0)   # tighter slack → higher risk
                    connected = True

            # (b) Shared gate overlap at same airport
            if not connected:
                if (ri["destination"] == rj["origin"]
                    and ri.get("gate_number",0) == rj.get("gate_number",0)
                    and ri.get("gate_number",0) > 0):
                    overlap = ri["actual_arrival"] - rj["scheduled_departure"]
                    if -30 <= overlap <= 60:  # within ±30-60 min window
                        risk = max(0, 1.0 - abs(overlap) / 60.0) * 0.6
                        connected = True

            # (c) Runway slot overlap at same airport
            if not connected:
                same_arr_dep = (ri["destination"] == rj["origin"])
                same_dep_dep = (ri["origin"] == rj["origin"])
                if same_arr_dep or same_dep_dep:
                    t_i = ri["actual_arrival"] if same_arr_dep else ri["actual_departure"]
                    t_j = rj["actual_departure"]
                    if abs(t_i - t_j) < 10:  # within 10 minutes
                        risk = max(0, 1.0 - abs(t_i - t_j) / 10.0) * 0.4
                        connected = True

            if connected and risk > 0.05:
                src_list.append(i)
                dst_list.append(j)
                weights.append(risk)

    if len(src_list) == 0:
        # ensure at least some edges (self-loops)
        for i in range(N):
            src_list.append(i); dst_list.append(i); weights.append(0.1)

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    edge_attr = torch.tensor(weights, dtype=torch.float32).unsqueeze(-1)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    data.flight_ids = df["flight_id"].tolist()
    data.num_nodes = N
    # Store the dataframe for environment
    data.schedule_df = df.copy()

    print(f"[GraphBuilder] Built conflict graph: {N} nodes, {edge_index.shape[1]} edges")
    return data


def load_and_build(csv_path=None):
    if csv_path is None:
        csv_path = os.path.join(PROC_DIR, "disrupted_schedule.csv")
    df = pd.read_csv(csv_path)
    return build_conflict_graph(df)


if __name__ == "__main__":
    graph = load_and_build()
    print(f"Node features shape: {graph.x.shape}")
    print(f"Edge index shape:    {graph.edge_index.shape}")
    print(f"Edge weights shape:  {graph.edge_attr.shape}")
