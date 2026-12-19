"""Train two independent base learners and combine their out-of-time logits."""

from dataclasses import dataclass

import numpy as np
import torch
from cohorts import DELAY, FEATURES, HORIZON, LOOKBACK, split, summaries
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn


class ChurnEncoder(nn.Module):
    def __init__(self, width=24):
        super().__init__()
        self.project = nn.Linear(len(FEATURES), width)
        self.position = nn.Parameter(torch.randn(1, LOOKBACK, width) * 0.1)
        block = nn.TransformerEncoderLayer(
            width,
            nhead=4,
            dim_feedforward=48,
            batch_first=True,
            dropout=0.1,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(block, num_layers=2)
        self.readout = nn.Linear(width, 1)

    def forward(self, history):
        z = self.encoder(self.project(history) + self.position)
        return self.readout(z[:, -1]).squeeze(-1)


@dataclass
class Learners:
    reference: object
    scaler: StandardScaler
    network: ChurnEncoder

    def logits(self, x):
        x_std = self.scaler.transform(x.reshape(-1, x.shape[-1])).reshape(x.shape)
        self.network.eval()
        with torch.no_grad():
            deep = self.network(torch.as_tensor(x_std, dtype=torch.float32)).numpy()
        linear = self.reference.decision_function(summaries(x))
        return np.column_stack((linear, deep))


def train(x, y, seed, epochs=9):
    torch.manual_seed(seed)
    reference = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    reference.fit(summaries(x), y)
    scaler = StandardScaler()
    normalized = scaler.fit_transform(x.reshape(-1, x.shape[-1])).reshape(x.shape)
    inputs = torch.as_tensor(normalized, dtype=torch.float32)
    labels = torch.as_tensor(y, dtype=torch.float32)
    network = ChurnEncoder()
    opt = torch.optim.AdamW(network.parameters(), lr=0.003)
    loss = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        network.train()
        for indices in torch.randperm(len(labels)).split(128):
            opt.zero_grad(set_to_none=True)
            objective = loss(network(inputs[indices]), labels[indices])
            objective.backward()
            nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            opt.step()
    return Learners(reference, scaler, network)


def backtest(panel, seed=42, epochs=9):
    """Exclude immature cohorts both for base learners and for the stack."""
    test_month = panel.as_of.max()
    train_idx, test_idx = split(panel, test_month)
    months = np.unique(panel.as_of[train_idx])
    if len(months) < 6:
        raise ValueError("Need six mature cohorts before the final test")
    predictions, targets, audit = [], [], []

    def fit_at(month, idx, val):
        audit.append(
            {
                "score_month": int(month),
                "latest_label_available": int(panel.as_of[idx].max() + HORIZON + DELAY),
                "n_fit": len(idx),
                "n_scored": len(val),
            }
        )
        model = train(panel.history[idx], panel.churn[idx], seed + int(month), epochs)
        return model.logits(panel.history[val])

    for month in months[-4:]:
        idx, val = split(panel, month)
        predictions.append(fit_at(month, idx, val))
        targets.append(panel.churn[val])
    meta = LogisticRegression().fit(np.vstack(predictions), np.concatenate(targets))
    logits = fit_at(test_month, train_idx, test_idx)
    probs = torch.sigmoid(torch.from_numpy(logits)).numpy()
    return (
        test_idx,
        {
            "Logistic": probs[:, 0],
            "Transformer": probs[:, 1],
            "Stack": meta.predict_proba(logits)[:, 1],
        },
        audit,
    )
