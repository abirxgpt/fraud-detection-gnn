
# 🚀 Fraud Detection through Graph Neural Networks (GNN)

This project applies **Graph Neural Networks (GNNs)** to detect fraudulent transactions using the **Elliptic Bitcoin Dataset**. The dataset represents real-world financial transaction networks, where each transaction is a node, and edges represent transaction flows.

We experiment with **GraphSAGE-based models** to classify transactions into **fraudulent** and **legitimate**, evaluating different architectures (2-layer, 3-layer, and 4-layer GraphSAGE).

---

## 📂 Project Structure

```
fraud-detection-gnn/
│── data/                     # (dataset goes here if allowed, else instructions in README)
│── models/                   # trained GNN models
│── notebooks/
│   └── Fraud_Detection_Through_GNN.ipynb
│── src/
│   ├── data_preprocessing.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── utils.py
│── requirements.txt
│── README.md
│── .gitignore

```

---

## 📊 Dataset

* **Name:** Elliptic Bitcoin Dataset
* **Nodes:** Transactions (with features like time-step, local structure, etc.)
* **Edges:** Directed transaction flows
* **Labels:**

  * `1` → Fraudulent
  * `0` → Legitimate
  * `-1` → Unlabeled (ignored during training/testing)

The dataset simulates **temporal transaction graphs**, where detecting fraudulent activity is a **highly imbalanced classification task**.

---

## 🧠 Models Implemented

We use **GraphSAGE** with varying depths:

* 🔹 **2-Layer GraphSAGE** (baseline)
* 🔹 **3-Layer GraphSAGE** (deeper representation)
* 🔹 **4-Layer GraphSAGE** (for richer embeddings)

Key techniques:

* Dropout regularization (0.5)
* Adam optimizer with weight decay
* Early stopping with patience
* Learning rate scheduling

---

## ⚙️ Installation & Setup

1. Clone the repository:

   ```bash
   git clone https://github.com/<your-username>/Fraud_Detection_Through_GNN.git
   cd Fraud_Detection_Through_GNN
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Add the **Elliptic dataset** inside the `data/` folder (instructions inside notebook).

---

## ▶️ Running the Notebook

Open Jupyter and run:

```bash
jupyter notebook Fraud_Detection_Through_GNN.ipynb
```

You can experiment with:

* Training 2, 3, and 4 layer GNN models
* Changing hidden dimension sizes
* Adjusting learning rate, dropout, and patience

---

## 📈 Results

* The models successfully classify transactions as **fraudulent vs. legitimate**.
* Deeper models (3-layer, 4-layer) show improved representation learning, though with risk of overfitting.
* Early stopping ensures optimal generalization.

---

## 🔮 Future Improvements

* Add **Graph Attention Networks (GAT)** for comparison
* Handle **temporal dynamics** explicitly (Dynamic GNNs)
* Apply **class imbalance techniques** (SMOTE, weighted loss)
* Integrate with **real-world FinTech anomaly detection pipelines**

---

## 🤝 Contributing

Pull requests are welcome! Please open an issue first to discuss proposed changes.

---

## 📜 License

This project is licensed under the MIT License.

---

✨ *Built with PyTorch Geometric, GraphSAGE, and a passion for applied graph learning.*

