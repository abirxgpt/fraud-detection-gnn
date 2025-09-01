import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

class GNNModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2, dropout=0.5):
        super(GNNModel, self).__init__()
        self.layers = nn.ModuleList()
        
        self.layers.append(SAGEConv(input_dim, hidden_dim))
        
        for _ in range(num_layers - 2):
            self.layers.append(SAGEConv(hidden_dim, hidden_dim))
        
        self.layers.append(SAGEConv(hidden_dim, output_dim))
        
        self.dropout = dropout

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        for conv in self.layers[:-1]:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.layers[-1](x, edge_index)
        return F.log_softmax(x, dim=1)
