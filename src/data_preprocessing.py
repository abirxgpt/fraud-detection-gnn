import torch
import pandas as pd
from torch_geometric.data import Data

def load_elliptic_data(features_path, edges_path, labels_path):
    features = pd.read_csv(features_path, index_col=0)
    edges = pd.read_csv(edges_path)
    labels = pd.read_csv(labels_path, index_col=0)

    y = torch.tensor(labels.values.flatten(), dtype=torch.long)

    edge_index = torch.tensor(edges.values.T, dtype=torch.long)

    x = torch.tensor(features.values, dtype=torch.float)

    data = Data(x=x, edge_index=edge_index, y=y)

    return data
