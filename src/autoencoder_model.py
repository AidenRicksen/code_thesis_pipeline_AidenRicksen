"""
Shallow autoencoder for non-linear representation learning.

Architecture:
    Input (26) -> ReLU(Linear(26, 16)) -> Linear(16, k) -> bottleneck
    bottleneck -> ReLU(Linear(k, 16))  -> Linear(16, 26) -> reconstruction
"""

import logging
import numpy as np
import pandas as pd
import torch  # Paszke et al. (2019)
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path

from config import (
    AE_BOTTLENECK_SIZES, AE_HIDDEN_DIM,
    AE_EPOCHS, AE_LEARNING_RATE, AE_BATCH_SIZE,
    AE_N_RUNS, AE_BASE_SEED,
    OUTPUTS_TABLES, OUTPUTS_LOGS, MODELS_DIR,
)

log = logging.getLogger(__name__)


class ShallowAutoencoder(nn.Module):
    """Shallow autoencoder with one hidden layer in encoder and decoder."""
    def __init__(self, input_dim: int, hidden_dim: int, bottleneck_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, bottleneck_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def get_encoder_weights(self) -> np.ndarray:
        """Effective input-to-bottleneck projection (W2 @ W1), shape (input_dim, bottleneck_dim)."""
        W1 = self.encoder[0].weight.detach().cpu().numpy()  # (hidden, input)
        W2 = self.encoder[2].weight.detach().cpu().numpy()  # (bottleneck, hidden)
        return (W2 @ W1).T                                   # (input, bottleneck)


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def train_one_run(
    X: np.ndarray,
    bottleneck_dim: int,
    hidden_dim: int = AE_HIDDEN_DIM,
    epochs: int = AE_EPOCHS,
    lr: float = AE_LEARNING_RATE,
    batch_size: int = AE_BATCH_SIZE,
    seed: int = 0,
    verbose: bool = False,
) -> tuple[ShallowAutoencoder, list[float]]:
    """Train one autoencoder run. Returns (model, loss_curve)."""
    _set_seed(seed)

    input_dim = X.shape[1]
    X_tensor  = torch.tensor(X, dtype=torch.float32)
    dataset   = TensorDataset(X_tensor)
    loader    = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model     = ShallowAutoencoder(input_dim, hidden_dim, bottleneck_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    loss_curve = []
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for (batch,) in loader:
            optimizer.zero_grad()
            recon = model(batch)
            loss  = criterion(recon, batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(batch)
        epoch_loss /= len(X)
        loss_curve.append(epoch_loss)

        if verbose and (epoch + 1) % 50 == 0:
            log.info(f"  Epoch {epoch+1}/{epochs} — MSE: {epoch_loss:.6f}")

    return model, loss_curve


def final_mse(model: ShallowAutoencoder, X: np.ndarray) -> float:
    """Reconstruction MSE on the full dataset."""
    model.eval()
    with torch.no_grad():
        X_t   = torch.tensor(X, dtype=torch.float32)
        recon = model(X_t)
        mse   = nn.MSELoss()(recon, X_t).item()
    return mse


def run_bottleneck_experiment(
    items_scaled: pd.DataFrame,
    bottleneck_sizes: list[int] = AE_BOTTLENECK_SIZES,
    n_runs: int = AE_N_RUNS,
    base_seed: int = AE_BASE_SEED,
    save: bool = True,
) -> dict:
    """Train n_runs autoencoders per bottleneck size and report mean/variance of reconstruction error."""
    X = items_scaled.values.astype(np.float32)
    results = {}

    for k in bottleneck_sizes:
        log.info(f"\n--- Bottleneck k={k} ({n_runs} runs) ---")
        mse_runs    = []
        loss_curves = []
        best_mse    = float('inf')
        best_model  = None
        best_seed_k = None
        best_curve  = None

        for run_idx in range(n_runs):
            seed = base_seed + run_idx
            model, curve = train_one_run(X, bottleneck_dim=k, seed=seed)
            mse = final_mse(model, X)
            mse_runs.append(mse)
            loss_curves.append(curve)

            if mse < best_mse:
                best_mse    = mse
                best_model  = model
                best_seed_k = seed
                best_curve  = curve

            if (run_idx + 1) % 10 == 0:
                log.info(
                    f"  Run {run_idx+1}/{n_runs} — "
                    f"MSE: {mse:.6f}, running mean: {np.mean(mse_runs):.6f}"
                )

        mse_mean = float(np.mean(mse_runs))
        mse_std  = float(np.std(mse_runs, ddof=1))
        log.info(f"k={k}: mean={mse_mean:.6f}, std={mse_std:.6f}, best={best_mse:.6f}")

        results[k] = {
            'mse_runs':        mse_runs,
            'mse_mean':        mse_mean,
            'mse_std':         mse_std,
            'loss_curves':     loss_curves,
            'best_model':      best_model,
            'best_seed':       best_seed_k,
            'best_loss_curve': best_curve,
        }

        if save:
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(
                best_model.state_dict(),
                MODELS_DIR / f"autoencoder_k{k}_best.pt"
            )

    if save:
        _save_mse_summary(results, bottleneck_sizes)

    return results


def _save_mse_summary(results: dict, bottleneck_sizes: list[int]) -> None:
    rows = []
    for k in bottleneck_sizes:
        r = results[k]
        rows.append({
            'bottleneck_k': k,
            'mse_mean':     round(r['mse_mean'], 6),
            'mse_std':      round(r['mse_std'],  6),
            'mse_min':      round(min(r['mse_runs']), 6),
            'mse_max':      round(max(r['mse_runs']), 6),
        })
    df = pd.DataFrame(rows).set_index('bottleneck_k')
    df.to_csv(OUTPUTS_TABLES / 'autoencoder_mse_summary.csv')
    log.info("Saved autoencoder_mse_summary.csv")


def get_latent_representations(
    model: ShallowAutoencoder,
    items_scaled: pd.DataFrame,
    bottleneck_dim: int,
) -> pd.DataFrame:
    """Extract bottleneck activations for all participants. Returns shape (N, k)."""
    model.eval()
    X = torch.tensor(items_scaled.values, dtype=torch.float32)
    with torch.no_grad():
        Z = model.encode(X).cpu().numpy()
    cols = [f"Z{i+1}" for i in range(bottleneck_dim)]
    return pd.DataFrame(Z, columns=cols, index=items_scaled.index)


def get_encoder_weight_matrix(
    model: ShallowAutoencoder,
    items: list[str],
    bottleneck_dim: int,
) -> pd.DataFrame:
    """Return the encoder weight matrix as a labelled DataFrame, shape (n_items, k)."""
    weights = model.get_encoder_weights()
    cols = [f"Z{i+1}" for i in range(bottleneck_dim)]
    return pd.DataFrame(weights, index=items, columns=cols)
