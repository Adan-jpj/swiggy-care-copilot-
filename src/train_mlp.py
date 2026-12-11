"""Train the Part C ticket MLP with the rubric-required MiniLM embeddings."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from .embeddings import encode, get_embedding_backend
from .data import read_tickets

ROOT = Path(__file__).resolve().parents[1]


def run():
    torch.manual_seed(42)
    np.random.seed(42)

    df = read_tickets(ROOT / "data/raw/tickets.csv")
    X = encode(df.ticket_text.tolist())
    y_encoder = LabelEncoder()
    y = y_encoder.fit_transform(df.category)

    train_idx, test_idx = train_test_split(
        np.arange(len(y)),
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    x_train = torch.tensor(X[train_idx], dtype=torch.float32)
    y_train = torch.tensor(y[train_idx], dtype=torch.long)
    x_test = torch.tensor(X[test_idx], dtype=torch.float32)

    model = nn.Sequential(
        nn.Linear(384, 128),
        nn.ReLU(),
        nn.Dropout(0.25),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, len(y_encoder.classes_)),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)
    criterion = nn.CrossEntropyLoss()
    loss_rows = []

    for epoch in range(1, 101):
        model.train()
        optimizer.zero_grad()
        logits = model(x_train)
        loss = criterion(logits, y_train)
        loss.backward()
        optimizer.step()
        if epoch % 10 == 0:
            loss_rows.append({"epoch": epoch, "training_loss": float(loss.item())})

    model.eval()
    with torch.no_grad():
        predictions = model(x_test).argmax(dim=1).cpu().numpy()

    y_true = y[test_idx]
    report = classification_report(
        y_true,
        predictions,
        labels=np.arange(len(y_encoder.classes_)),
        target_names=y_encoder.classes_,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(
        y_true, predictions, labels=np.arange(len(y_encoder.classes_))
    )

    model_dir = ROOT / "models"
    processed_dir = ROOT / "data/processed"
    model_dir.mkdir(exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "state_dict": model.state_dict(),
            "classes": y_encoder.classes_.tolist(),
            "embedding_model": get_embedding_backend(),
            "embedding_dimension": 384,
            "random_state": 42,
        },
        model_dir / "ticket_mlp_v1.pt",
    )

    output = {
        "embedding_backend": get_embedding_backend(),
        "embedding_dimension": 384,
        "train_rows": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
        "random_state": 42,
        "epochs": 100,
        "loss": loss_rows,
        "metrics": report,
        "macro_f1": float(f1_score(y_true, predictions, average="macro")),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "class_names": y_encoder.classes_.tolist(),
        "confusion_matrix": matrix.tolist(),
    }
    output_path = processed_dir / "mlp_metrics.json"
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    run()
