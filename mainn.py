import torch
import torch.nn as nn
import torch.optim as optim

from utils import set_seed, split_indices, evaluate_classification
from model import FuzzyGT


def generate_dummy_data(num_nodes=2708, input_dim=1433, num_classes=7):
    x = torch.randn(num_nodes, input_dim)
    y = torch.randint(0, num_classes, (num_nodes,))
    return x, y


def train():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    num_nodes = 2708
    input_dim = 1433
    num_classes = 7

    x, y = generate_dummy_data(num_nodes, input_dim, num_classes)

    train_idx, val_idx, test_idx = split_indices(num_nodes)

    x = x.to(device)
    y = y.to(device)

    model = FuzzyGT(
        input_dim=input_dim,
        hidden_dim=128,
        num_classes=num_classes,
        num_layers=2,
        heads=4,
        dropout=0.1,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=5e-4)

    model.train()
    for epoch in range(1, 21):
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits[train_idx], y[train_idx])
        loss.backward()
        optimizer.step()

        print(f"Epoch {epoch:03d} | Loss: {loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        logits = model(x)
        preds = logits.argmax(dim=1)

    y_true = y[test_idx].cpu().numpy()
    y_pred = preds[test_idx].cpu().numpy()

    metrics = evaluate_classification(y_true, y_pred)
    print("
Test Metrics:")
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Micro-F1 : {metrics['micro_f1']:.4f}")
    print(f"Macro-F1 : {metrics['macro_f1']:.4f}")
    print("
Classification Report:")
    print(metrics["report"])


if __name__ == "__main__":
    train()
