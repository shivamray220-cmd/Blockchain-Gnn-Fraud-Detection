from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
N = 1200
rng = np.random.default_rng(SEED)

out = Path("data")
out.mkdir(exist_ok=True)

# Synthetic blockchain-style transaction nodes.
# Suspicious transactions are more likely to have unusual amount,
# burst activity, high fan-out, and high-risk neighbor exposure.
tx_id = np.arange(N)
amount = rng.lognormal(mean=2.0, sigma=1.0, size=N)
degree = rng.poisson(3, N) + 1
velocity = rng.gamma(2.0, 1.0, N)
unique_counterparties = rng.poisson(2.5, N) + 1
fee_ratio = np.clip(rng.beta(2, 15, N), 0.001, 0.5)

risk_score = (
    0.55 * (amount > np.quantile(amount, .88)).astype(float)
    + 0.35 * (degree > np.quantile(degree, .85)).astype(float)
    + 0.40 * (velocity > np.quantile(velocity, .90)).astype(float)
    + 0.25 * (unique_counterparties > np.quantile(unique_counterparties, .85)).astype(float)
    + 0.10 * (fee_ratio > np.quantile(fee_ratio, .90)).astype(float)
    + rng.normal(0, .18, N)
)
threshold = np.quantile(risk_score, .86)
label = (risk_score >= threshold).astype(int)

df = pd.DataFrame({
    "tx_id": tx_id,
    "amount": amount,
    "degree": degree,
    "velocity": velocity,
    "unique_counterparties": unique_counterparties,
    "fee_ratio": fee_ratio,
    "label": label,
})

# Directed transaction relationships. We bias some edges toward similar
# risk profiles to create meaningful graph structure.
edges = []
for i in range(N):
    k = int(rng.integers(1, 5))
    candidates = rng.choice(N, size=k, replace=False)
    for j in candidates:
        if i != j:
            edges.append((i, int(j)))

# Add extra local connectivity around suspicious nodes.
fraud_nodes = np.where(label == 1)[0]
for i in fraud_nodes:
    candidates = rng.choice(fraud_nodes, size=min(3, len(fraud_nodes)), replace=False)
    for j in candidates:
        if i != j:
            edges.append((int(i), int(j)))

edge_df = pd.DataFrame(edges, columns=["source", "target"]).drop_duplicates()
df.to_csv(out / "transactions.csv", index=False)
edge_df.to_csv(out / "edges.csv", index=False)

print(f"Generated {len(df):,} transactions and {len(edge_df):,} graph edges.")
print(f"Suspicious rate: {df.label.mean():.2%}")
