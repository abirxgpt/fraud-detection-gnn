from src.data_preprocessing import load_elliptic_data
from src.model import GNNModel
from src.train import train_model
from src.evaluate import evaluate_model
from src.utils import split_masks
import torch

if __name__ == "__main__":
    data = load_elliptic_data(
        "data/elliptic_txs_features.csv",
        "data/elliptic_txs_edgelist.csv",
        "data/elliptic_txs_classes.csv"
    )

    train_mask, val_mask, test_mask = split_masks(data)

    model = GNNModel(
        input_dim=data.num_node_features,
        hidden_dim=64,
        output_dim=2,
        num_layers=3
    )

    trained_model = train_model(model, data, train_mask, val_mask, test_mask)
    acc, f1, report = evaluate_model(trained_model, data, test_mask)

    print("Test Accuracy:", acc)
    print("Test F1 Score:", f1)
    print(report)

    torch.save(trained_model.state_dict(), "models/gnn_fraud_model.pth")
