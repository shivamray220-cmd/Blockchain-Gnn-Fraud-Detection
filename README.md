# AI-Driven Fraud Detection in Blockchain Transactions using GNNs

**Interview-ready portfolio project**

This project demonstrates graph-based fraud-risk classification on blockchain-style transaction data using a Graph Convolutional Network (GCN) with PyTorch Geometric.

> **Important:** The included dataset is synthetic and is intended for demonstration/training. For a production/research claim, replace it with a documented public dataset such as the Elliptic Bitcoin Dataset and report the exact evaluation protocol.

## Architecture

Transaction records → graph construction → node features → GCN layers → fraud probability → Streamlit dashboard

## Features

- Synthetic blockchain transaction generator
- Graph construction from transaction relationships
- GCN node-classification model
- Train/validation/test masks
- Precision, recall, F1 and ROC-AUC
- Confusion matrix
- Streamlit demo
- Single-transaction risk prediction
- Reproducible training script

## Setup

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
python src/generate_data.py
python src/train.py
streamlit run app.py
```

PyTorch Geometric's current documentation supports installation with `pip install torch_geometric` after PyTorch is installed.

## What to say in an interview

"I modeled blockchain transactions as a graph because a transaction is not independent: its connected transactions and neighboring wallet activity can provide useful relational signals. I used a GCN to aggregate neighborhood information and classify transaction nodes as normal or suspicious. I kept train/validation/test masks separate and evaluated with F1 and ROC-AUC rather than relying only on accuracy."

## Dataset note

The demo dataset intentionally contains a learnable synthetic pattern so the complete pipeline can run quickly on a laptop. Do not describe its results as results from the real Bitcoin/Elliptic dataset.
