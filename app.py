import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

st.set_page_config(page_title="Blockchain Fraud GNN", page_icon="🔎", layout="wide")

FEATURES = ["amount", "degree", "velocity", "unique_counterparties", "fee_ratio"]

class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden=32):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden)
        self.conv2 = GCNConv(hidden, hidden)
        self.classifier = torch.nn.Linear(hidden, 2)

    def forward(self, data):
        x = F.relu(self.conv1(data.x, data.edge_index))
        x = F.relu(self.conv2(x, data.edge_index))
        return self.classifier(x)

st.title("🔎 Blockchain Fraud Detection using GNN")
st.caption("Interview demo — synthetic transaction graph")

tx_path = Path("data/transactions.csv")
edge_path = Path("data/edges.csv")
model_path = Path("models/gcn_fraud_model.pt")

if not (tx_path.exists() and edge_path.exists() and model_path.exists()):
    st.warning("Run `python src/generate_data.py` and `python src/train.py` first.")
    st.stop()

df = pd.read_csv(tx_path)
edges = pd.read_csv(edge_path)
ckpt = torch.load(model_path, map_location="cpu")

scaler_mean = np.array(ckpt["scaler_mean"])
scaler_scale = np.array(ckpt["scaler_scale"])
X = ((df[FEATURES].values - scaler_mean) / scaler_scale).astype("float32")
edge_index = torch.tensor(edges[["source", "target"]].values.T, dtype=torch.long)
edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
data = Data(x=torch.tensor(X), edge_index=edge_index)

model = GCN(len(FEATURES))
model.load_state_dict(ckpt["model_state"])
model.eval()

with torch.no_grad():
    probabilities = model(data).softmax(dim=1)[:, 1].numpy()

left, right = st.columns(2)
left.metric("Transactions", f"{len(df):,}")
left.metric("Suspicious in demo data", f"{df.label.mean():.1%}")

st.subheader("Transaction risk lookup")
tx_id = st.number_input("Transaction ID", min_value=0, max_value=len(df)-1, value=0, step=1)
row = df.iloc[int(tx_id)]
p = float(probabilities[int(tx_id)])

c1, c2, c3 = st.columns(3)
c1.metric("Fraud probability", f"{p:.1%}")
c2.metric("Model decision", "FRAUD RISK" if p >= .5 else "NORMAL")
c3.metric("True demo label", "Fraud" if row.label == 1 else "Normal")

st.dataframe(pd.DataFrame([row]), use_container_width=True)

st.subheader("Top-risk transactions")
view = df.copy()
view["fraud_probability"] = probabilities
st.dataframe(view.sort_values("fraud_probability", ascending=False).head(15), use_container_width=True)
