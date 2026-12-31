"""Score models/gnn_fraud_model.pth on the notebook's test split and print the README table.

Put the three Elliptic CSV files in data/ first (see README.md), then run:

    python evaluate_checkpoint.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import train_test_split
from torch_geometric.nn import SAGEConv

ROOT = Path(__file__).parent
ILLICIT, LICIT, UNKNOWN = 0, 1, -1  # the order the model was trained with


class GraphSAGE(torch.nn.Module):
    """The notebook's two-layer network. Dropout is left out: it only runs in training."""

    def __init__(self, features, hidden=64):
        super().__init__()
        self.conv1 = SAGEConv(features, hidden)
        self.conv2 = SAGEConv(hidden, hidden)
        self.lin = torch.nn.Linear(hidden, 2)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        return self.lin(x)


def load(folder):
    nodes = pd.read_csv(folder / "elliptic_txs_features.csv", header=None).rename(columns={0: "txId"})
    edges = pd.read_csv(folder / "elliptic_txs_edgelist.csv")
    classes = pd.read_csv(folder / "elliptic_txs_classes.csv", dtype={"class": str})

    # Elliptic calls illicit "1" and licit "2".
    nodes = nodes.merge(classes, on="txId", how="left")
    labels = nodes["class"].map({"1": ILLICIT, "2": LICIT, "unknown": UNKNOWN}).to_numpy()

    row = pd.Series(range(len(nodes)), index=nodes["txId"])
    edge_index = torch.tensor(np.stack([row[edges["txId1"]].to_numpy(), row[edges["txId2"]].to_numpy()]))
    x = torch.tensor(nodes.drop(columns=["txId", "class"]).to_numpy(), dtype=torch.float)
    return x, edge_index, labels


def main():
    x, edge_index, labels = load(ROOT / "data")

    model = GraphSAGE(x.shape[1])
    model.load_state_dict(torch.load(ROOT / "models" / "gnn_fraud_model.pth", map_location="cpu"))
    model.eval()
    with torch.no_grad():
        scores = F.softmax(model(x, edge_index), dim=1).numpy()

    # Same split as the notebook: a random 20%, then only the labelled transactions.
    _, test = train_test_split(np.arange(len(labels)), test_size=0.2, stratify=labels, random_state=42)
    test = test[labels[test] != UNKNOWN]
    fraud = labels[test] == ILLICIT
    flagged = scores[test].argmax(axis=1) == ILLICIT
    (clean_ok, false_alarm), (missed, caught) = confusion_matrix(fraud, flagged)

    recall, precision = caught / (caught + missed), caught / (caught + false_alarm)
    print(f"test transactions   {len(test):,} ({fraud.sum()} illicit)")
    print(f"accuracy            {(clean_ok + caught) / len(test):.1%} (always answering licit: {1 - fraud.mean():.1%})")
    print(f"fraud caught        {recall:.1%} ({caught} of {fraud.sum()})")
    print(f"precision           {precision:.1%} ({false_alarm} false alarms)")
    print(f"F1 for fraud        {2 * precision * recall / (precision + recall):.3f}")
    print(f"PR-AUC for fraud    {average_precision_score(fraud, scores[test][:, ILLICIT]):.3f}")


if __name__ == "__main__":
    main()
