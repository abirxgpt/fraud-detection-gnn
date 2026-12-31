# Finding fraud in the Bitcoin graph

<img src="docs/sleeve.png" align="right" width="260" alt="Record sleeve for Fraud GNN: a network of black dots with one red ring in it">

A graph neural network that spots illicit Bitcoin transactions by looking at who pays whom, and not only at each payment by itself.

It is trained on the [Elliptic dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set): 203,769 real transactions joined by 234,355 payments, each described by 166 numbers. Only 4,545 are known to be illicit.

<br clear="right">

## Results

The trained model in this repo, on 9,313 labelled transactions it never saw in training:

| | This model | Always answering "clean" |
| --- | --- | --- |
| Fraud caught | **78.9%** (717 of 909) | 0% |
| Right when it raises a flag | **93.1%** (53 false alarms) | |
| F1 for fraud | **0.854** | 0 |
| PR-AUC for fraud | **0.903** | 0.098 |
| Accuracy | 97.4% | 90.2% |

Accuracy is last on purpose. Nine out of ten transactions are clean, so a model that never flags anything already scores 90%.

`python evaluate_checkpoint.py` prints these numbers again.

## What I tried

| Model | Tested on | F1 for fraud | |
| --- | --- | --- | --- |
| GCN, 2 layers | The latest 20% in time | 0.24 | Baseline. Caught 18% of the fraud |
| **GraphSAGE, 2 layers and a linear head** | A random 20% | **0.854** | The model in `models/` |
| GraphSAGE, 2 to 4 layers, label smoothing | A random 20% | 0 | Gave up and answered "clean" every time |

The first two rows are tested on different splits, so the gap between them is not all down to the model. The latest transactions are the harder test.

```mermaid
flowchart LR
    A[166 features<br/>per transaction] --> B[GraphSAGE layer<br/>64 units]
    G[Who paid whom] --> B
    B --> C[GraphSAGE layer<br/>64 units]
    G --> C
    C --> D[Linear layer] --> E[Illicit or clean]
```

Trained on the whole graph at once with Adam, 0.5 dropout, weight decay and early stopping.

## Run it

```bash
git clone https://github.com/abirxgpt/fraud-detection-gnn.git
cd fraud-detection-gnn
pip install -r requirements.txt
```

Download the three CSV files from [Kaggle](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) (about 700 MB unpacked) and put them in a folder called `data/`. Then:

```bash
python evaluate_checkpoint.py
```

It takes about a minute on a laptop, and no graphics card is needed.

The experiments are in [the notebook](notebooks/Fraud_Detection_Through_GNN.ipynb), which was run on Google Colab. It expects the CSV files in its own folder. When you run it from the top, add `import numpy as np` to the first cell of imports.

## Good to know

- **A random split is the easy test.** Fraud changes over time, and in real life you only have the past to learn from. The fair test is to train on the early time steps and test on the later ones. That is next.
- **The labels are easy to mix up.** The model uses 0 for illicit and 1 for clean. In the notebook's first printed report those two names are swapped. The tables above have them the right way round.
- **`main.py` and `src/` are unfinished.** They are a start at turning the notebook into a package, but they cannot read the raw Elliptic files yet.

## Credit

Data: M. Weber and others, [Anti-Money Laundering in Bitcoin](https://arxiv.org/abs/1908.02591), 2019. Built with [PyTorch Geometric](https://github.com/pyg-team/pytorch_geometric).

MIT licence. By [Abir Gupta](https://github.com/abirxgpt).
