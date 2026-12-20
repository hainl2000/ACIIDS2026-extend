"""Tree-ensemble pair classifiers in place of the LDAGM gated network (config.PAIR_CLASSIFIERS): random forest,
LightGBM and XGBoost.

A pair's input is [node embedding of its lncRNA, node embedding of its disease, its scores], read on one graph of the
cross-fitting plan. LDAGM shows each training pair in one version drawn anew every epoch; a tree ensemble is fitted
once, so it gets one row per (training pair, drawable version), weighted by the version probability (each pair's
weights sum to 1): the expectation over the versions that LDAGM samples. Settings are fixed in advance
(RANDOM_FOREST_PARAMS, LIGHTGBM_PARAMS, XGBOOST_PARAMS); every model runs on one thread with the pair classifier's
seed, so a fold's result does not depend on how many jobs run in parallel.
"""
import lightgbm
import numpy as np
import xgboost
from sklearn.ensemble import RandomForestClassifier

import config

PROBABILITY_CLIP_RATE = 1e-6    # random-forest probabilities are clipped to [rate, 1 - rate] before the log-odds


def build_pair_inputs(node_embeddings_by_graph, pairs, graph_indices, pair_features):
    """(n_pairs, 2 * embedding_dim + n_features) float32. node_embeddings_by_graph (n_graphs, n_nodes, embedding_dim)
    array; pairs (n_pairs, 2) node ids, which are the rows of node_embeddings_by_graph; graph_indices (n_pairs,) the
    graph each pair reads; pair_features (n_pairs, n_features)."""
    lncrna_embeddings = node_embeddings_by_graph[graph_indices, pairs[:, 0]]
    disease_embeddings = node_embeddings_by_graph[graph_indices, pairs[:, 1]]
    return np.concatenate([lncrna_embeddings, disease_embeddings, pair_features], 1).astype(np.float32)


def build_version_rows(version_probabilities):
    """(pair_row_indices, version_indices, version_row_weights), one entry per drawable (pair, version):
    version_probabilities (n_pairs, n_versions) -> weights normalised to sum to 1 per pair."""
    pair_row_indices, version_indices = np.nonzero(version_probabilities > 0)
    normalized_probabilities = version_probabilities / version_probabilities.sum(1, keepdims=True)
    return pair_row_indices, version_indices, normalized_probabilities[pair_row_indices, version_indices]


def _build_untrained_model(pair_classifier_name, pair_classifier_seed):
    if pair_classifier_name == "random_forest":
        return RandomForestClassifier(**config.RANDOM_FOREST_PARAMS, random_state=pair_classifier_seed, n_jobs=1)
    if pair_classifier_name == "lightgbm":
        return lightgbm.LGBMClassifier(**config.LIGHTGBM_PARAMS, random_state=pair_classifier_seed, n_jobs=1,
                                       deterministic=True, force_row_wise=True, verbose=-1)
    if pair_classifier_name == "xgboost":
        return xgboost.XGBClassifier(**config.XGBOOST_PARAMS, random_state=pair_classifier_seed, n_jobs=1)
    raise ValueError(f"not a tree-ensemble pair classifier: {pair_classifier_name}")


def train_ensemble_pair_classifier(pair_classifier_name, node_embeddings_by_graph, train_pairs, train_labels,
                                   graph_indices_by_version, version_probabilities, train_features_by_version,
                                   pair_classifier_seed):
    """The fitted pair_classifier_name model. train_pairs (n_pairs, 2) node ids, train_labels (n_pairs,) 0/1;
    graph_indices_by_version and version_probabilities (n_pairs, n_versions); train_features_by_version (n_pairs,
    n_versions, n_features); node_embeddings_by_graph (n_graphs, n_nodes, embedding_dim) tensor or array."""
    node_embeddings_by_graph = np.asarray(node_embeddings_by_graph)
    pair_row_indices, version_indices, version_row_weights = build_version_rows(version_probabilities)
    version_row_inputs = build_pair_inputs(
        node_embeddings_by_graph, train_pairs[pair_row_indices],
        graph_indices_by_version[pair_row_indices, version_indices],
        train_features_by_version[pair_row_indices, version_indices])
    model = _build_untrained_model(pair_classifier_name, pair_classifier_seed)
    model.fit(version_row_inputs, train_labels[pair_row_indices].astype(int), sample_weight=version_row_weights)
    return model


def _predict_logits(model, pair_inputs):
    """(n_pairs,) float64 log-odds of the positive class: the boosters' raw margin, the random forest's clipped
    probability turned into log-odds."""
    if isinstance(model, lightgbm.LGBMClassifier):
        return model.predict(pair_inputs, raw_score=True).astype(np.float64)
    if isinstance(model, xgboost.XGBClassifier):
        return model.predict(pair_inputs, output_margin=True).astype(np.float64)
    positive_probabilities = np.clip(model.predict_proba(pair_inputs)[:, list(model.classes_).index(1)],
                                     PROBABILITY_CLIP_RATE, 1 - PROBABILITY_CLIP_RATE)
    return np.log(positive_probabilities / (1 - positive_probabilities))


def predict_ensemble_pair_logits(model, node_embeddings_by_graph, pairs, pair_features, graph_index=0):
    """(n_pairs,) float64 logits of pairs (node ids) with their features (n_pairs, n_features), reading the node
    embeddings at graph_index of node_embeddings_by_graph (default graph 0)."""
    graph_indices = np.full(len(pairs), graph_index)
    return _predict_logits(model, build_pair_inputs(np.asarray(node_embeddings_by_graph), pairs, graph_indices,
                                                    pair_features))


def predict_expected_version_logits(model, node_embeddings_by_graph, pairs, graph_indices_by_version,
                                    version_probabilities, features_by_version):
    """(n_pairs,) float64: each training pair's logits on the graphs of its versions (where its own link is hidden),
    averaged with its version probabilities, as cross_fitted_ldagm.predict_expected_version_logits."""
    pair_row_indices, version_indices, version_row_weights = build_version_rows(version_probabilities)
    version_logits = _predict_logits(model, build_pair_inputs(
        np.asarray(node_embeddings_by_graph), pairs[pair_row_indices],
        graph_indices_by_version[pair_row_indices, version_indices],
        features_by_version[pair_row_indices, version_indices]))
    return np.bincount(pair_row_indices, minlength=len(pairs), weights=version_row_weights * version_logits)
