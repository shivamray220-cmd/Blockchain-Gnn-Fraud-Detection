from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

FEATURES = ["amount", "degree", "velocity", "unique_counterparties", "fee_ratio"]

df = pd.read_csv("data/transactions.csv")
edges = pd.read_csv("data/edges.csv")

scaler = StandardScaler()
X = scaler.fit_transform(df[FEATURES]).astype(np.float32)
y = torch.tensor(df["label"].values, dtype=torch.long)

edge_index = torch.tensor(edges[["source", "target"]].values.T, dtype=torch.long)
# Make message passing effectively undirected for this demo.
edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)

n = len(df)
perm = torch.randperm(n)
train_end = int(.70 * n)
val_end = int(.85 * n)

train_mask = torch.zeros(n, dtype=torch.bool)
val_mask = torch.zeros(n, dtype=torch.bool)
test_mask = torch.zeros(n, dtype=torch.bool)
train_mask[perm[:train_end]] = True
val_mask[perm[train_end:val_end]] = True
test_mask[perm[val_end:]] = True

data = Data(
    x=torch.tensor(X),
    edge_index=edge_index,
    y=y,
    train_mask=train_mask,
    val_mask=val_mask,
    test_mask=test_mask,
)

class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden=32):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden)
        self.conv2 = GCNConv(hidden, hidden)
        self.classifier = torch.nn.Linear(hidden, 2)

    def forward(self, data):
        x = self.conv1(data.x, data.edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.25, training=self.training)
        x = self.conv2(x, data.edge_index)
        x = F.relu(x)
        return self.classifier(x)

model = GCN(data.num_features)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
criterion = torch.nn.CrossEntropyLoss()

best_val = -1
best_state = None

for epoch in range(1, 101):
    model.train()
    optimizer.zero_grad()
    logits = model(data)
    loss = criterion(logits[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()

    model.eval()
    with torch.no_grad():
        val_prob = logits[data.val_mask].softmax(dim=1)[:, 1]
        val_pred = logits[data.val_mask].argmax(dim=1)
        val_f1 = f1_score(data.y[data.val_mask].cpu(), val_pred.cpu(), zero_division=0)
        if val_f1 > best_val:
            best_val = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    logits = model(data)
    prob = logits.softmax(dim=1)[:, 1].cpu().numpy()
    pred = logits.argmax(dim=1).cpu().numpy()

yt = data.y.cpu().numpy()
mask = data.test_mask.cpu().numpy()
metrics = {
    "accuracy": accuracy_score(yt[mask], pred[mask]),
    "precision": precision_score(yt[mask], pred[mask], zero_division=0),
    "recall": recall_score(yt[mask], pred[mask], zero_division=0),
    "f1": f1_score(yt[mask], pred[mask], zero_division=0),
    "roc_auc": roc_auc_score(yt[mask], prob[mask]),
}
print("Test metrics:")
for k, v in metrics.items():
    print(f"{k}: {v:.4f}")
print("Confusion matrix:")
print(confusion_matrix(yt[mask], pred[mask]))

Path("models").mkdir(exist_ok=True)
torch.save({
    "model_state": model.state_dict(),
    "features": FEATURES,
    "scaler_mean": scaler.mean_.tolist(),
    "scaler_scale": scaler.scale_.tolist(),
}, "models/gcn_fraud_model.pt")
print("Saved models/gcn_fraud_model.pt")
