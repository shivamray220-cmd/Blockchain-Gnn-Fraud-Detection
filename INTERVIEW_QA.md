# Interview Q&A — Blockchain Fraud Detection with GNN

### 1. Why GNN instead of a normal tabular model?
Blockchain transactions have relationships. A tabular model mainly sees each transaction's own features, while a GNN can aggregate information from connected transactions.

### 2. What is a node?
In this project, each transaction is represented as a graph node.

### 3. What is an edge?
An edge represents a relationship between two transactions in the transaction graph.

### 4. What is node classification?
The model predicts a class for each node. Here the classes are normal and suspicious.

### 5. Why GCN?
GCN is a strong, interpretable starting architecture for learning from graph neighborhoods. It aggregates transformed neighbor information through graph convolution layers.

### 6. What features did you use?
Transaction amount, degree/activity, velocity, unique counterparties and fee ratio in the demo dataset.

### 7. Why standardize features?
The raw features have different scales. Standardization makes optimization more stable.

### 8. Why F1 score?
Fraud datasets are often imbalanced. F1 balances precision and recall and is more informative than accuracy alone.

### 9. What is a false positive?
A legitimate transaction predicted as fraudulent.

### 10. What is a false negative?
A fraudulent transaction predicted as legitimate. In fraud detection, false negatives can be particularly costly.

### 11. How would you improve the project?
Use a documented real dataset such as Elliptic, use temporal/inductive splitting to avoid leakage, compare against Random Forest/logistic regression, tune the decision threshold, and add explainability.

### 12. What is the biggest limitation of your current demo?
The included data is synthetic. It demonstrates the complete engineering pipeline but is not evidence of real-world fraud-detection performance.

### 13. How would you deploy it?
Containerize the model/API, expose inference through an API, add a streaming transaction source, log predictions, monitor drift, and retrain using reviewed labels.

### 30-second explanation
"I built a graph-based fraud detection system where blockchain transactions are nodes and transaction relationships are edges. I engineered transaction activity features, standardized them, and trained a two-layer GCN with PyTorch Geometric for node classification. The dashboard lets an interviewer select a transaction and see its predicted fraud probability. I evaluate using precision, recall, F1 and ROC-AUC, and I would use a temporal leakage-free split with a real blockchain dataset for a production version."
