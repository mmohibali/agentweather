from __future__ import annotations

import copy
import random

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def _set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class _LSTMNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 48, dropout: float = 0.15) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 24),
            nn.ReLU(),
            nn.Linear(24, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class SequenceLSTMForecaster:
    """PyTorch 2-layer LSTM with train-only scaling and 24-hour lookback windows."""

    def __init__(
        self,
        task: str = "regression",
        seq_len: int = 24,
        hidden_dim: int = 48,
        epochs: int = 18,
        batch_size: int = 256,
        lr: float = 1.5e-3,
        patience: int = 4,
        seed: int = 42,
    ) -> None:
        self.task = task
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.patience = patience
        self.seed = seed

        self.x_scaler = StandardScaler()
        self.y_mean_: float = 0.0
        self.y_std_: float = 1.0
        self.input_dim_: int = 0
        self.state_dict_: dict[str, torch.Tensor] | None = None

    def _build_sequences(self, X_scaled: np.ndarray, indices: np.ndarray) -> np.ndarray:
        """Build (N, seq_len, F) windows ending at each index t (using t-seq_len+1 .. t)."""
        n_rows, n_feat = X_scaled.shape
        seqs = np.zeros((len(indices), self.seq_len, n_feat), dtype=np.float32)
        for out_i, t in enumerate(indices):
            start = t - self.seq_len + 1
            if start >= 0:
                seqs[out_i] = X_scaled[start : t + 1]
            else:
                # Pad leading edge with earliest available observation (strictly non-future)
                pad_len = -start
                seqs[out_i, :pad_len] = X_scaled[0]
                seqs[out_i, pad_len:] = X_scaled[: t + 1]
        return seqs

    def fit(
        self,
        X_full: np.ndarray,
        train_indices: np.ndarray,
        y_train: np.ndarray,
        val_indices: np.ndarray,
        y_val: np.ndarray,
    ) -> "SequenceLSTMForecaster":
        _set_seed(self.seed)
        device = torch.device("cpu")

        # Fit scaler STRICTLY on training indices to prevent leakage
        self.x_scaler.fit(X_full[train_indices])
        X_scaled = np.clip(self.x_scaler.transform(X_full), -10.0, 10.0).astype(np.float32)
        self.input_dim_ = X_scaled.shape[1]

        X_tr_seq = self._build_sequences(X_scaled, train_indices)
        X_va_seq = self._build_sequences(X_scaled, val_indices)

        if self.task == "regression":
            self.y_mean_ = float(np.mean(y_train))
            self.y_std_ = float(np.std(y_train)) if float(np.std(y_train)) > 1e-6 else 1.0
            y_tr_norm = ((y_train - self.y_mean_) / self.y_std_).astype(np.float32)
            y_va_norm = ((y_val - self.y_mean_) / self.y_std_).astype(np.float32)
            criterion: nn.Module = nn.MSELoss()
        else:
            y_tr_norm = y_train.astype(np.float32)
            y_va_norm = y_val.astype(np.float32)
            pos = float(np.sum(y_tr_norm == 1.0))
            neg = float(np.sum(y_tr_norm == 0.0))
            pos_weight = torch.tensor([min(10.0, neg / max(pos, 1.0))], dtype=torch.float32)
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        train_loader = DataLoader(
            TensorDataset(torch.from_numpy(X_tr_seq), torch.from_numpy(y_tr_norm)),
            batch_size=self.batch_size,
            shuffle=True,
        )
        X_va_t = torch.from_numpy(X_va_seq).to(device)
        y_va_t = torch.from_numpy(y_va_norm).to(device)

        net = _LSTMNet(self.input_dim_, hidden_dim=self.hidden_dim).to(device)
        optimizer = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-4)

        best_loss = float("inf")
        best_state = copy.deepcopy(net.state_dict())
        stale_epochs = 0

        for _ in range(self.epochs):
            net.train()
            for xb, yb in train_loader:
                optimizer.zero_grad()
                loss = criterion(net(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()

            net.eval()
            with torch.no_grad():
                val_loss = float(criterion(net(X_va_t), y_va_t).item())

            if val_loss < best_loss - 1e-4:
                best_loss = val_loss
                best_state = copy.deepcopy(net.state_dict())
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= self.patience:
                    break

        self.state_dict_ = {k: v.cpu() for k, v in best_state.items()}
        return self

    def predict_indices(self, X_full: np.ndarray, indices: np.ndarray) -> np.ndarray:
        if self.state_dict_ is None:
            raise RuntimeError("SequenceLSTMForecaster is not fitted.")
        X_scaled = np.clip(self.x_scaler.transform(X_full), -10.0, 10.0).astype(np.float32)
        seqs = self._build_sequences(X_scaled, indices)

        net = _LSTMNet(self.input_dim_, hidden_dim=self.hidden_dim)
        net.load_state_dict(self.state_dict_)
        net.eval()

        preds: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(seqs), 512):
                batch = torch.from_numpy(seqs[start : start + 512])
                out = net(batch).numpy()
                preds.append(out)
        raw = np.concatenate(preds, axis=0)

        if self.task == "regression":
            return raw * self.y_std_ + self.y_mean_
        # Return calibrated probability in 0..100%
        probs = 1.0 / (1.0 + np.exp(-np.clip(raw, -20.0, 20.0)))
        return probs * 100.0