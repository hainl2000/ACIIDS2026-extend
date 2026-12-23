"""Masked VGAE: node embeddings of a heterogeneous lncRNA / disease / miRNA graph.

Encoder: an MLP on the rows of the heterogeneous adjacency (-> VGAE_HIDDEN_DIM -> mu and log_var of EMBEDDING_DIM);
decoder: inner product. Every epoch a random MASK_EDGE_RATE of the association edges, plus the lncRNA-disease rows of
MASK_ROW_RATE of the lncRNAs, are hidden from the input (a variant may set other rates: Variant.mask_edge_rate,
Variant.mask_row_rate); the loss reconstructs them, with the non-edges, on the association blocks only
(lncRNA-disease, lncRNA-miRNA, miRNA-disease).

With use_input_masking False (node-embedding model "unmasked_vgae", an ablation of the masking) it is a plain VGAE
(Kipf and Welling, 2016) with the same encoder, decoder, loss and settings: nothing is hidden, the input is the whole
adjacency every epoch and the loss reconstructs every entry of the association blocks, edges and non-edges.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config


class MaskedVGAE(nn.Module):
    def __init__(self, n_nodes, hidden_dim, embedding_dim):
        super().__init__()
        self.hidden_layer = nn.Sequential(nn.Linear(n_nodes, hidden_dim), nn.ReLU())
        self.mu_layer = nn.Linear(hidden_dim, embedding_dim)
        self.log_var_layer = nn.Linear(hidden_dim, embedding_dim)

    def forward(self, heterogeneous_adjacency):
        """(edge_logits (n_nodes, n_nodes), mu, log_var (n_nodes, embedding_dim)) of the rows of the adjacency."""
        hidden_activations = self.hidden_layer(heterogeneous_adjacency)
        mu, log_var = self.mu_layer(hidden_activations), self.log_var_layer(hidden_activations)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * log_var) if self.training else mu
        return z @ z.t(), mu, log_var


def build_association_block_mask(n_lncrnas, n_diseases, n_mirnas):
    """(n_nodes, n_nodes) bool: the lncRNA-disease, lncRNA-miRNA and miRNA-disease blocks, both directions."""
    disease_end = n_lncrnas + n_diseases
    association_block_mask = np.zeros((disease_end + n_mirnas, disease_end + n_mirnas), dtype=bool)
    association_block_mask[:n_lncrnas, n_lncrnas:] = True
    association_block_mask[n_lncrnas:, :n_lncrnas] = True
    association_block_mask[n_lncrnas:disease_end, disease_end:] = True
    association_block_mask[disease_end:, n_lncrnas:disease_end] = True
    return association_block_mask


def train_masked_vgae(heterogeneous_adjacency, n_lncrnas, n_diseases, n_mirnas, vgae_seed,
                      embedding_dim=config.EMBEDDING_DIM, device="cpu", use_input_masking=True,
                      mask_edge_rate=config.MASK_EDGE_RATE, mask_row_rate=config.MASK_ROW_RATE):
    """MaskedVGAE (latent size embedding_dim) trained on the heterogeneous adjacency (n_nodes, n_nodes), nodes ordered
    lncRNAs, diseases, miRNAs, on device (the initial weights are drawn on the CPU, the masks on device). Every epoch
    each association edge is hidden with probability mask_edge_rate, and every lncRNA-disease edge of a random
    mask_row_rate of the lncRNAs (at least one). With use_input_masking False no edge is hidden: the input is the whole
    adjacency and every association-block entry is scored (plain VGAE)."""
    torch.manual_seed(vgae_seed)
    rng = np.random.default_rng(vgae_seed)
    adjacency = torch.as_tensor(heterogeneous_adjacency, dtype=torch.float32, device=device)
    association_block_mask = torch.as_tensor(build_association_block_mask(n_lncrnas, n_diseases, n_mirnas),
                                             device=device)
    edge_node_ids = torch.nonzero(torch.triu(association_block_mask, 1) & (adjacency > 0.5))
    lncrna_disease_edge_mask = ((edge_node_ids[:, 0] < n_lncrnas) & (edge_node_ids[:, 1] >= n_lncrnas) &
                                (edge_node_ids[:, 1] < n_lncrnas + n_diseases))
    model = MaskedVGAE(adjacency.shape[1], config.VGAE_HIDDEN_DIM, embedding_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.VGAE_LEARNING_RATE)
    n_nodes = adjacency.shape[0]
    for _ in range(config.VGAE_EPOCHS):
        model.train()
        optimizer.zero_grad()
        if use_input_masking:
            hidden_edge_mask = torch.rand(len(edge_node_ids), device=device) < mask_edge_rate
            hidden_row_lncrna_ids = torch.as_tensor(rng.choice(
                n_lncrnas, size=max(1, int(mask_row_rate * n_lncrnas)), replace=False), device=device)
            hidden_edge_mask |= lncrna_disease_edge_mask & torch.isin(edge_node_ids[:, 0], hidden_row_lncrna_ids)
            hidden_edge_node_ids = edge_node_ids[hidden_edge_mask]
            input_adjacency = adjacency.clone()
            input_adjacency[hidden_edge_node_ids[:, 0], hidden_edge_node_ids[:, 1]] = 0.0
            input_adjacency[hidden_edge_node_ids[:, 1], hidden_edge_node_ids[:, 0]] = 0.0
            scored_mask = association_block_mask & (adjacency < 0.5)
            scored_mask[hidden_edge_node_ids[:, 0], hidden_edge_node_ids[:, 1]] = True
            scored_mask[hidden_edge_node_ids[:, 1], hidden_edge_node_ids[:, 0]] = True
        else:
            input_adjacency, scored_mask = adjacency, association_block_mask
        edge_logits, mu, log_var = model(input_adjacency)
        targets = adjacency[scored_mask]
        n_positive_targets = targets.sum()
        reconstruction_loss = F.binary_cross_entropy_with_logits(
            edge_logits[scored_mask], targets, pos_weight=(targets.numel() - n_positive_targets) / n_positive_targets)
        kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp()) / n_nodes
        (reconstruction_loss + config.VGAE_KL_WEIGHT * kl_loss).backward()
        optimizer.step()
    return model


def compute_node_embeddings(model, heterogeneous_adjacency):
    """(n_nodes, embedding_dim) float32: the trained encoder's mean (mu) of every node (computed on the model's
    device)."""
    model.eval()
    model_device = next(model.parameters()).device
    with torch.no_grad():
        _, node_embeddings, _ = model(torch.as_tensor(heterogeneous_adjacency, dtype=torch.float32,
                                                      device=model_device))
    return node_embeddings.cpu().numpy().astype(np.float32)


def standardize_columns(matrix):
    """Each column z-scored (columns with a standard deviation below 1e-8 are only centred)."""
    column_stds = matrix.std(axis=0)
    column_stds[column_stds < 1e-8] = 1.0
    return (matrix - matrix.mean(axis=0)) / column_stds
