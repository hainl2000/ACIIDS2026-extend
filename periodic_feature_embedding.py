"""Periodic embeddings of numerical features: the PLR module of Gorishniy, Rubachev and Babenko, "On Embeddings for
Numerical Features in Tabular Deep Learning", NeurIPS 2022 (Eq. 2 and Table 2: PLR = ReLU o Linear o Periodic).

Each feature x_j (a quantile-normalised score) is embedded on its own; no parameter is shared between features:
    periodic values = [sin(2 pi c_j x_j), cos(2 pi c_j x_j)]   c_j: (n_frequencies,), trainable, initialised N(0, sigma)
    z_j = ReLU(W_j periodic values + b_j)                      W_j: (2 n_frequencies, embedding_dim)
and the n_features embeddings are concatenated into one (n_features * embedding_dim) vector.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class PeriodicEncodingSettings:
    frequency_init_std: float   # sigma: standard deviation of the initial frequencies
    n_frequencies: int          # k: frequencies per feature (2 k periodic values)
    embedding_dim: int          # d: size of one feature's embedding


class PeriodicFeatureEmbedding(nn.Module):
    """frequencies (n_features, n_frequencies); weights (n_features, 2 n_frequencies, embedding_dim) and biases
    (n_features, embedding_dim), initialised like one nn.Linear per feature."""

    def __init__(self, n_features, settings):
        super().__init__()
        self.frequencies = nn.Parameter(torch.randn(n_features, settings.n_frequencies) * settings.frequency_init_std)
        periodic_dim = 2 * settings.n_frequencies
        weight_bound = 1 / math.sqrt(periodic_dim)
        self.weights = nn.Parameter(torch.empty(n_features, periodic_dim, settings.embedding_dim).uniform_(
            -weight_bound, weight_bound))
        self.biases = nn.Parameter(torch.empty(n_features, settings.embedding_dim).uniform_(
            -weight_bound, weight_bound))

    def forward(self, pair_features):
        """(batch, n_features * embedding_dim) from pair_features (batch, n_features)."""
        phases = 2 * math.pi * self.frequencies * pair_features.unsqueeze(-1)    # (batch, n_features, n_frequencies)
        periodic_values = torch.cat([torch.sin(phases), torch.cos(phases)], -1)
        feature_embeddings = F.relu(torch.einsum("bfp,fpe->bfe", periodic_values, self.weights) + self.biases)
        return feature_embeddings.flatten(1)
