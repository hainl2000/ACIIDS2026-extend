"""Masked VGAE: node embeddings of a heterogeneous lncRNA / disease / miRNA graph.

Encoder: an MLP on the rows of the heterogeneous adjacency (-> VGAE_HIDDEN_DIM -> mu and log_var of EMBEDDING_DIM);
decoder: inner product. Every epoch a random MASK_EDGE_RATE of the association edges, plus the lncRNA-disease rows of
MASK_ROW_RATE of the lncRNAs, are hidden from the input (a variant may set other rates: Variant.mask_edge_rate,
Variant.mask_row_rate); the loss reconstructs them, with the non-edges, on the association blocks only
(lncRNA-disease, lncRNA-miRNA, miRNA-disease).

With is_variational False (node-embedding model "masked_gae", an ablation of the variational part) it is a masked
graph autoencoder with the same layers, masks and reconstruction loss: z = mu while training too, and no KL term (the
Gaussian noise is still drawn, then dropped, so the masks of every epoch are those of the masked VGAE).

With use_input_masking False (node-embedding model "unmasked_vgae", or "unmasked_gae" without the variational part:
ablations of the masking) it is a plain VGAE (or GAE)
(Kipf and Welling, 2016) with the same encoder, decoder, loss and settings: nothing is hidden, the input is the whole
adjacency every epoch and the loss reconstructs every entry of the association blocks, edges and non-edges.

The encoder is the MLP unless a variant sets another (Variant.vgae_encoder, one of config.VGAE_ENCODERS): "gcn", the
two-layer GCN of Kipf and Welling (MaskedGCNVGAE), or "relational_gcn", a two-layer relational GCN
(MaskedRelationalGCNVGAE). Both have one hidden layer of VGAE_HIDDEN_DIM on featureless nodes (X = I) and recompute their
propagation from the masked input every epoch; masks, decoder, loss and settings stay the MLP's.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config

# the relations of the relational GCN encoder: the three within-type similarity blocks (one relation), then each
# association block, both directions
ASSOCIATION_RELATION_ENTITY_PAIRS = (("lncrna", "disease"), ("lncrna", "mirna"), ("mirna", "disease"))
VGAE_RELATION_NAMES = ("similarity",) + tuple(f"{row_entity}_{column_entity}"
                                              for row_entity, column_entity in ASSOCIATION_RELATION_ENTITY_PAIRS)


def _draw_latent_sample(mu, log_var, is_training, is_variational=True):
    """z: mu plus Gaussian noise of variance exp(log_var) while training (reparameterisation), mu in evaluation. With
    is_variational False (masked GAE) z is mu while training too; the noise is still drawn, so the random stream (and
    with it every later mask) is that of the masked VGAE."""
    if not is_training:
        return mu
    gaussian_noise = torch.randn_like(mu)
    return mu + gaussian_noise * torch.exp(0.5 * log_var) if is_variational else mu


class MaskedVGAE(nn.Module):
    def __init__(self, n_nodes, hidden_dim, embedding_dim):
        super().__init__()
        self.is_variational = True      # False: masked GAE (z = mu while training; set by build_masked_vgae)
        self.hidden_layer = nn.Sequential(nn.Linear(n_nodes, hidden_dim), nn.ReLU())
        self.mu_layer = nn.Linear(hidden_dim, embedding_dim)
        self.log_var_layer = nn.Linear(hidden_dim, embedding_dim)

    def forward(self, heterogeneous_adjacency):
        """(edge_logits (n_nodes, n_nodes), mu, log_var (n_nodes, embedding_dim)) of the rows of the adjacency."""
        hidden_activations = self.hidden_layer(heterogeneous_adjacency)
        mu, log_var = self.mu_layer(hidden_activations), self.log_var_layer(hidden_activations)
        z = _draw_latent_sample(mu, log_var, self.training, self.is_variational)
        return z @ z.t(), mu, log_var


def compute_gcn_normalized_adjacency(heterogeneous_adjacency):
    """(n_nodes, n_nodes) D^-1/2 (A + I) D^-1/2 of Kipf and Welling: A is the adjacency with its diagonal (the
    similarities of a node with itself) replaced by the self-loops of weight 1, D the row sums of A + I."""
    adjacency_with_self_loops = heterogeneous_adjacency.clone()
    adjacency_with_self_loops.fill_diagonal_(1.0)
    inverse_sqrt_degrees = adjacency_with_self_loops.sum(dim=1).rsqrt()
    return inverse_sqrt_degrees[:, None] * adjacency_with_self_loops * inverse_sqrt_degrees[None, :]


class MaskedGCNVGAE(MaskedVGAE):
    """MaskedVGAE with the GCN encoder of Kipf and Welling (2016) on featureless nodes (X = I). The layers, and so the
    initial weights of a seed, are MaskedVGAE's; only the propagation differs:
        H = ReLU(A_hat X W_0),   mu = A_hat H W_mu,   log_var = A_hat H W_sigma,   A_hat = D^-1/2 (A + I) D^-1/2,
    so a node's embedding reads its neighbours up to two steps away (one for the MLP)."""

    def forward(self, heterogeneous_adjacency):
        """(edge_logits (n_nodes, n_nodes), mu, log_var (n_nodes, embedding_dim)) of the graph of the adjacency."""
        normalized_adjacency = compute_gcn_normalized_adjacency(heterogeneous_adjacency)
        hidden_activations = self.hidden_layer(normalized_adjacency)
        propagated_activations = normalized_adjacency @ hidden_activations
        mu, log_var = self.mu_layer(propagated_activations), self.log_var_layer(propagated_activations)
        z = _draw_latent_sample(mu, log_var, self.training, self.is_variational)
        return z @ z.t(), mu, log_var


def build_relation_block_masks(n_lncrnas, n_diseases, n_mirnas):
    """(n_relations, n_nodes, n_nodes) bool, relations in VGAE_RELATION_NAMES order: the lncRNA-lncRNA,
    disease-disease and miRNA-miRNA blocks without their diagonals, then each association block of
    ASSOCIATION_RELATION_ENTITY_PAIRS, both directions."""
    disease_end = n_lncrnas + n_diseases
    n_nodes = disease_end + n_mirnas
    node_slices_by_entity = {"lncrna": slice(0, n_lncrnas), "disease": slice(n_lncrnas, disease_end),
                             "mirna": slice(disease_end, n_nodes)}
    relation_block_masks = np.zeros((len(VGAE_RELATION_NAMES), n_nodes, n_nodes), dtype=bool)
    for node_slice in node_slices_by_entity.values():
        relation_block_masks[0, node_slice, node_slice] = True
    np.fill_diagonal(relation_block_masks[0], False)
    for relation_index, (row_entity, column_entity) in enumerate(ASSOCIATION_RELATION_ENTITY_PAIRS, start=1):
        row_nodes, column_nodes = node_slices_by_entity[row_entity], node_slices_by_entity[column_entity]
        relation_block_masks[relation_index, row_nodes, column_nodes] = True
        relation_block_masks[relation_index, column_nodes, row_nodes] = True
    return relation_block_masks


def compute_mean_normalized_relation_adjacencies(heterogeneous_adjacency, relation_block_masks):
    """(n_relations, n_nodes, n_nodes): each relation's block of the adjacency with every row divided by its sum (a
    row without a link of the relation stays zero), so a node receives the weighted mean of its neighbours under each
    relation, whatever the relation's density."""
    relation_adjacencies = heterogeneous_adjacency[None] * relation_block_masks
    relation_degrees = relation_adjacencies.sum(dim=2, keepdim=True)
    return relation_adjacencies / relation_degrees.clamp(min=1e-12)


class MaskedRelationalGCNVGAE(nn.Module):
    """VGAE whose encoder is a two-layer relational GCN (Schlichtkrull et al., 2018) on featureless nodes (X = I):
        h_i' = W_self h_i + b + sum over relations r of W_r (weighted mean of h_j over the neighbours j of i under r),
    ReLU after the hidden layer, none after mu and log_var. Each relation of VGAE_RELATION_NAMES has its own weights and
    its own normalisation, and a node keeps its own term, so the dense similarity blocks do not drown the association
    links (with the GCN normalisation they carry about 83-94% of a lncRNA's message). Sizes, decoder and loss are
    MaskedVGAE's."""

    def __init__(self, n_lncrnas, n_diseases, n_mirnas, hidden_dim, embedding_dim):
        super().__init__()
        self.is_variational = True      # False: masked GAE (z = mu while training; set by build_masked_vgae)
        n_nodes = n_lncrnas + n_diseases + n_mirnas
        n_relations = len(VGAE_RELATION_NAMES)
        self.register_buffer("relation_block_masks",
                             torch.as_tensor(build_relation_block_masks(n_lncrnas, n_diseases, n_mirnas)),
                             persistent=False)
        self.hidden_self_layer = nn.Linear(n_nodes, hidden_dim)
        self.hidden_relation_layers = nn.ModuleList(nn.Linear(n_nodes, hidden_dim, bias=False)
                                                    for _ in range(n_relations))
        self.mu_self_layer = nn.Linear(hidden_dim, embedding_dim)
        self.mu_relation_layers = nn.ModuleList(nn.Linear(hidden_dim, embedding_dim, bias=False)
                                                for _ in range(n_relations))
        self.log_var_self_layer = nn.Linear(hidden_dim, embedding_dim)
        self.log_var_relation_layers = nn.ModuleList(nn.Linear(hidden_dim, embedding_dim, bias=False)
                                                     for _ in range(n_relations))

    def forward(self, heterogeneous_adjacency):
        """(edge_logits (n_nodes, n_nodes), mu, log_var (n_nodes, embedding_dim)) of the graph of the adjacency."""
        relation_adjacencies = compute_mean_normalized_relation_adjacencies(heterogeneous_adjacency,
                                                                            self.relation_block_masks)
        # with X = I, W_self X is the transposed weight matrix, one row per node
        hidden_self_terms = self.hidden_self_layer.weight.t() + self.hidden_self_layer.bias
        hidden_activations = F.relu(hidden_self_terms + sum(
            relation_layer(relation_adjacency)
            for relation_layer, relation_adjacency in zip(self.hidden_relation_layers, relation_adjacencies)))
        relation_messages = [relation_adjacency @ hidden_activations for relation_adjacency in relation_adjacencies]
        mu = self.mu_self_layer(hidden_activations) + sum(
            relation_layer(relation_message)
            for relation_layer, relation_message in zip(self.mu_relation_layers, relation_messages))
        log_var = self.log_var_self_layer(hidden_activations) + sum(
            relation_layer(relation_message)
            for relation_layer, relation_message in zip(self.log_var_relation_layers, relation_messages))
        z = _draw_latent_sample(mu, log_var, self.training, self.is_variational)
        return z @ z.t(), mu, log_var


def build_masked_vgae(vgae_encoder, n_lncrnas, n_diseases, n_mirnas, embedding_dim, is_variational=True):
    """The untrained masked VGAE with the encoder vgae_encoder (one of config.VGAE_ENCODERS), a VGAE_HIDDEN_DIM hidden
    layer and an embedding_dim latent; its initial weights come from torch's current random state. With
    is_variational False it is the masked GAE of the same layers (module docstring)."""
    n_nodes = n_lncrnas + n_diseases + n_mirnas
    if vgae_encoder == "mlp":
        model = MaskedVGAE(n_nodes, config.VGAE_HIDDEN_DIM, embedding_dim)
    elif vgae_encoder == "gcn":
        model = MaskedGCNVGAE(n_nodes, config.VGAE_HIDDEN_DIM, embedding_dim)
    elif vgae_encoder == "relational_gcn":
        model = MaskedRelationalGCNVGAE(n_lncrnas, n_diseases, n_mirnas, config.VGAE_HIDDEN_DIM, embedding_dim)
    else:
        raise ValueError(f"unknown VGAE encoder {vgae_encoder}")
    model.is_variational = is_variational
    return model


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
                      mask_edge_rate=config.MASK_EDGE_RATE, mask_row_rate=config.MASK_ROW_RATE,
                      vgae_encoder=config.VGAE_ENCODER, is_variational=True):
    """Masked VGAE with the encoder vgae_encoder (build_masked_vgae; latent size embedding_dim) trained on the
    heterogeneous adjacency (n_nodes, n_nodes), nodes ordered lncRNAs, diseases, miRNAs, on device (the initial weights
    are drawn on the CPU, the masks on device). Every epoch each association edge is hidden with probability
    mask_edge_rate, and every lncRNA-disease edge of a random mask_row_rate of the lncRNAs (at least one; none, and no
    draw, when mask_row_rate is 0: the ablation without row masking). With
    use_input_masking False no edge is hidden: the input is the whole adjacency and every association-block entry is
    scored (plain VGAE). With is_variational False the model is the masked GAE: z = mu while training, no KL term."""
    torch.manual_seed(vgae_seed)
    rng = np.random.default_rng(vgae_seed)
    adjacency = torch.as_tensor(heterogeneous_adjacency, dtype=torch.float32, device=device)
    association_block_mask = torch.as_tensor(build_association_block_mask(n_lncrnas, n_diseases, n_mirnas),
                                             device=device)
    edge_node_ids = torch.nonzero(torch.triu(association_block_mask, 1) & (adjacency > 0.5))
    lncrna_disease_edge_mask = ((edge_node_ids[:, 0] < n_lncrnas) & (edge_node_ids[:, 1] >= n_lncrnas) &
                                (edge_node_ids[:, 1] < n_lncrnas + n_diseases))
    model = build_masked_vgae(vgae_encoder, n_lncrnas, n_diseases, n_mirnas, embedding_dim, is_variational).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.VGAE_LEARNING_RATE)
    n_nodes = adjacency.shape[0]
    for _ in range(config.VGAE_EPOCHS):
        model.train()
        optimizer.zero_grad()
        if use_input_masking:
            hidden_edge_mask = torch.rand(len(edge_node_ids), device=device) < mask_edge_rate
            if mask_row_rate > 0:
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
        if is_variational:
            (reconstruction_loss + config.VGAE_KL_WEIGHT * kl_loss).backward()
        else:
            reconstruction_loss.backward()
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
