"""Cross-fitted LDAGM: the LDAGM gated network on a pair's cross-fitted node embeddings and structural scores.

For a lncRNA-disease pair read on graph g (its drawn version's chunk graph in training, graph 0 for test pairs):
    layer input = W_embedding [embedding_g(lncRNA) || embedding_g(disease)] + W_features (scores of the pair on graph g)
    -> LDAGM_N_LAYERS x (HiddenLayer, AggregateLayer of LDAGM.py) -> linear -> logit.
With periodic encoding settings, the scores are first embedded one by one (periodic_feature_embedding.py, PLR) and
W_features reads the concatenated (n_features * embedding_dim) vector. With branch_combination "concat", the two
projections have hidden_dim / 2 outputs each and are concatenated instead of summed.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config
from LDAGM import AggregateLayer, HiddenLayer
from periodic_feature_embedding import PeriodicFeatureEmbedding


class CrossFittedLDAGM(nn.Module):
    """node_embeddings_by_graph: (n_graphs, n_nodes, embedding_dim) float32, nodes ordered lncRNAs then diseases (then
    miRNAs, never read); zero vectors in the variants without node embeddings.
    periodic_encoding_settings: None = the scores enter through one Linear layer; else a PeriodicEncodingSettings.
    branch_combination: one of config.BRANCH_COMBINATIONS."""

    def __init__(self, node_embeddings_by_graph, n_lncrnas, n_features, hidden_dim=config.LDAGM_HIDDEN_DIM,
                 n_layers=config.LDAGM_N_LAYERS, dropout_rate=config.DROPOUT_RATE, periodic_encoding_settings=None,
                 branch_combination="sum"):
        super().__init__()
        self.register_buffer("node_embeddings_by_graph", node_embeddings_by_graph)
        self.n_lncrnas = n_lncrnas
        self.branch_combination = branch_combination
        branch_dim = hidden_dim if branch_combination == "sum" else hidden_dim // 2
        embedding_dim = node_embeddings_by_graph.shape[-1]
        self.embedding_projection = nn.Sequential(nn.Linear(2 * embedding_dim, branch_dim), nn.Dropout(dropout_rate))
        self.hidden_layers = nn.ModuleList([HiddenLayer(hidden_dim, dropout_rate) for _ in range(n_layers)])
        self.aggregate_layers = nn.ModuleList([AggregateLayer(hidden_dim) for _ in range(n_layers)])
        self.output_layer = nn.Sequential(nn.Dropout(dropout_rate), nn.Linear(hidden_dim, 1))
        if periodic_encoding_settings is None:
            self.feature_projection = nn.Linear(n_features, branch_dim)
        else:
            self.feature_projection = nn.Sequential(
                PeriodicFeatureEmbedding(n_features, periodic_encoding_settings),
                nn.Linear(n_features * periodic_encoding_settings.embedding_dim, branch_dim))

    def forward(self, lncrna_indices, disease_indices, graph_indices, pair_features):
        """(batch,) logits; indices (batch,) int64, pair_features (batch, n_features)."""
        pair_embeddings = torch.cat([self.node_embeddings_by_graph[graph_indices, lncrna_indices],
                                     self.node_embeddings_by_graph[graph_indices, self.n_lncrnas + disease_indices]], 1)
        projected_embeddings = self.embedding_projection(pair_embeddings)
        projected_features = self.feature_projection(pair_features)
        if self.branch_combination == "sum":
            layer_input = projected_embeddings + projected_features
        else:
            layer_input = torch.cat([projected_embeddings, projected_features], 1)
        hidden_state = aggregated_state = layer_input
        for hidden_layer, aggregate_layer in zip(self.hidden_layers, self.aggregate_layers):
            hidden_state = hidden_layer(hidden_state)
            aggregated_state = aggregate_layer(hidden_state, aggregated_state)
        return self.output_layer(aggregated_state).squeeze(-1)


def _build_batches(n_pairs, shuffle):
    """Index tensors of BATCH_SIZE pairs (shuffled with torch's global generator when shuffle)."""
    pair_order = torch.randperm(n_pairs) if shuffle else torch.arange(n_pairs)
    return [pair_order[start:start + config.BATCH_SIZE] for start in range(0, n_pairs, config.BATCH_SIZE)]


def draw_versions(version_probabilities, rng):
    """(n_pairs,) one version index per pair; version_probabilities (n_pairs, n_versions), zero = never drawn."""
    cumulative_probabilities = np.cumsum(version_probabilities, 1)
    cumulative_probabilities = cumulative_probabilities / cumulative_probabilities[:, -1:]
    return np.argmax(cumulative_probabilities > rng.random(len(version_probabilities))[:, None], axis=1)


def train_cross_fitted_ldagm(model, train_pairs, train_labels, graph_indices_by_version, version_probabilities,
                             train_features_by_version, version_draw_rng, n_epochs=config.TRAINING_EPOCHS,
                             stop_after_epoch=None):
    """Adam on the binary cross-entropy for n_epochs epochs; every epoch each training pair (node ids,
    (n_pairs, 2); labels (n_pairs,)) is shown in a version drawn anew, reading that version's graph and features
    (train_features_by_version (n_pairs, n_versions, n_features)). stop_after_epoch: None, or a function called after
    every epoch (no argument) that returns True to end the training there (early stopping)."""
    n_lncrnas = model.n_lncrnas
    train_lncrna_indices = torch.tensor(train_pairs[:, 0])
    train_disease_indices = torch.tensor(train_pairs[:, 1] - n_lncrnas)
    train_label_tensor = torch.tensor(train_labels, dtype=torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    pair_row_indices = np.arange(len(graph_indices_by_version))
    train_features_tensor = torch.tensor(train_features_by_version, dtype=torch.float32)
    for _ in range(n_epochs):
        drawn_versions = draw_versions(version_probabilities, version_draw_rng)
        graph_indices = torch.tensor(graph_indices_by_version[pair_row_indices, drawn_versions])
        drawn_features = train_features_tensor[torch.tensor(pair_row_indices), torch.tensor(drawn_versions)]
        model.train()
        for batch_indices in _build_batches(len(train_label_tensor), shuffle=True):
            optimizer.zero_grad()
            logits = model(train_lncrna_indices[batch_indices], train_disease_indices[batch_indices],
                           graph_indices[batch_indices], drawn_features[batch_indices])
            loss = F.binary_cross_entropy_with_logits(logits, train_label_tensor[batch_indices])
            loss.backward()
            optimizer.step()
        if stop_after_epoch is not None and stop_after_epoch():
            break
    return model


def _predict_logits_on_graphs(model, pairs, graph_indices, pair_features):
    """(n_pairs,) float64 logits of pairs (node ids), each read on its graph (graph_indices (n_pairs,) int64 tensor)
    with its features (n_pairs, n_features)."""
    model.eval()
    lncrna_indices = torch.tensor(pairs[:, 0])
    disease_indices = torch.tensor(pairs[:, 1] - model.n_lncrnas)
    pair_features_tensor = torch.tensor(pair_features, dtype=torch.float32)
    with torch.no_grad():
        return torch.cat([model(lncrna_indices[batch_indices], disease_indices[batch_indices],
                                graph_indices[batch_indices], pair_features_tensor[batch_indices])
                          for batch_indices in _build_batches(len(pairs), shuffle=False)]).numpy().astype(np.float64)


def predict_pair_logits(model, pairs, pair_features, graph_index=0):
    """(n_pairs,) float64 logits of pairs (node ids) with their features (n_pairs, n_features), reading the node
    embeddings at graph_index of the model's node_embeddings_by_graph (default graph 0)."""
    return _predict_logits_on_graphs(model, pairs, torch.full((len(pairs),), graph_index, dtype=torch.long),
                                     pair_features)


def predict_expected_version_logits(model, pairs, graph_indices_by_version, version_probabilities, features_by_version):
    """(n_pairs,) float64: each training pair's logits on the graphs of its versions (where its own link is hidden),
    averaged with its version probabilities. pairs (n_pairs, 2) node ids; graph_indices_by_version and
    version_probabilities (n_pairs, n_versions); features_by_version (n_pairs, n_versions, n_features)."""
    pair_row_indices, version_indices = np.nonzero(version_probabilities > 0)
    version_logits = _predict_logits_on_graphs(
        model, pairs[pair_row_indices], torch.tensor(graph_indices_by_version[pair_row_indices, version_indices]),
        features_by_version[pair_row_indices, version_indices])
    normalized_probabilities = version_probabilities / version_probabilities.sum(1, keepdims=True)
    return np.bincount(pair_row_indices, minlength=len(pairs),
                       weights=normalized_probabilities[pair_row_indices, version_indices] * version_logits)
