import torch
from sklearn.metrics import accuracy_score, f1_score, classification_report

def evaluate_model(model, data, mask):
    model.eval()
    with torch.no_grad():
        out = model(data)
        pred = out[mask].argmax(dim=1)
        y_true = data.y[mask]
    
    acc = accuracy_score(y_true.cpu(), pred.cpu())
    f1 = f1_score(y_true.cpu(), pred.cpu(), average="weighted")
    report = classification_report(y_true.cpu(), pred.cpu())
    
    return acc, f1, report
