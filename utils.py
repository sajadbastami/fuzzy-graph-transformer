import os
import random
import numpy as np
import torch
import networkx as nx

from sklearn.metrics import accuracy_score, f1_score, classification_report


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def normalize_features(x: torch.Tensor) -> torch.Tensor:
    row_sum = x.sum(dim=1, keepdim=True).clamp(min=1e-12)
    return x / row_sum


def split_indices(num_nodes: int, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, seed=42):
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
    rng = np.random.default_rng(seed)
    indices = np.arange(num_nodes)
    rng.shuffle(indices)

    train_end = int(num_nodes * train_ratio)
    val_end = train_end + int(num_nodes * val_ratio)

    train_idx = indices[:train_end]
    val_idx = indices[train_end:val_end]
    test_idx = indices[val_end:]

    return train_idx, val_idx, test_idx


def tensor_to_device(data, device):
    if isinstance(data, torch.Tensor):
        return data.to(device)
    return data


def evaluate_classification(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    micro_f1 = f1_score(y_true, y_pred, average="micro")
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    report = classification_report(y_true, y_pred, digits=4)
    return {
        "accuracy": acc,
        "micro_f1": micro_f1,
        "macro_f1": macro_f1,
        "report": report,
    }


def build_nx_graph(edge_index, num_nodes):
    g = nx.Graph()
    g.add_nodes_from(range(num_nodes))
    edges = edge_index.t().cpu().numpy().tolist()
    g.add_edges_from(edges)
    return g


def compute_degree_features(edge_index, num_nodes):
    deg = torch.zeros(num_nodes, dtype=torch.float32)
    src = edge_index[0]
    deg.scatter_add_(0, src, torch.ones_like(src, dtype=torch.float32))
    return deg.view(-1, 1)
