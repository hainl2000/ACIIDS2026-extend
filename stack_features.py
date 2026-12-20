"""The 13 structural scores of every lncRNA-disease pair of a graph (config.STACK_FEATURE_NAMES), and the features of
the training pairs in each of their versions.

All scores are computed from one lncRNA-disease graph (KronRLS kernels recomputed from it):
  KronRLS            lncRNA PBPA x disease semantic kernel, lncRNA GIP x disease GIP kernel
  log degrees        log1p of the lncRNA's and of the disease's number of links
  3-path             paths lncRNA - disease' - lncRNA' - disease: log1p count, resource allocation
  miRNA path         paths lncRNA - miRNA - disease: log1p count, resource allocation
  shared miRNA       disease profile of the lncRNAs sharing miRNAs with the lncRNA (Jaccard-weighted)
  semantic           max / mean semantic similarity of the disease to the lncRNA's known diseases
  GIP-CF             GIP-weighted collaborative filtering over lncRNAs / over diseases
"""
import numpy as np

import similarities


# ------------------------------------------------------------------ KronRLS
def compute_psd_eigendecomposition(kernel):
    """(eigenvalues clipped at 0, eigenvectors) of the symmetrised kernel."""
    eigenvalues, eigenvectors = np.linalg.eigh((kernel + kernel.T) / 2)
    return np.clip(eigenvalues, 0, None), eigenvectors


def compute_kronrls_scores(lncrna_eigendecomposition, disease_eigendecomposition, lncrna_disease_adjacency, sigma):
    """(n_lncrnas, n_diseases) KronRLS scores of the graph with regularisation sigma."""
    lncrna_eigenvalues, lncrna_eigenvectors = lncrna_eigendecomposition
    disease_eigenvalues, disease_eigenvectors = disease_eigendecomposition
    eigenvalue_products = np.outer(lncrna_eigenvalues, disease_eigenvalues)
    return lncrna_eigenvectors @ ((eigenvalue_products / (eigenvalue_products + sigma)) * (
        lncrna_eigenvectors.T @ lncrna_disease_adjacency @ disease_eigenvectors)) @ disease_eigenvectors.T


def build_kronrls_kernel_pairs(lncrna_disease_adjacency, disease_semantic_similarity):
    """[(lncrna_pbpa_kernel, disease_semantic_kernel), (lncrna_gip_kernel, disease_gip_kernel)] of the graph,
    diagonals set to 1."""
    lncrna_gip_kernel, disease_gip_kernel = similarities.compute_lncrna_disease_gip_similarities(
        lncrna_disease_adjacency)
    lncrna_pbpa_kernel = similarities.compute_vectorized_pbpa_similarity(disease_semantic_similarity,
                                                                         lncrna_disease_adjacency)
    disease_semantic_kernel = disease_semantic_similarity.copy()
    for kernel in (lncrna_pbpa_kernel, lncrna_gip_kernel, disease_semantic_kernel, disease_gip_kernel):
        np.fill_diagonal(kernel, 1.0)
    return [(lncrna_pbpa_kernel, disease_semantic_kernel), (lncrna_gip_kernel, disease_gip_kernel)]


# ------------------------------------------------------------------ path and neighbourhood scores
def _compute_safe_reciprocals(values):
    """1 / values where values > 0, else 0."""
    return np.divide(1.0, values, out=np.zeros_like(values, dtype=float), where=values > 0)


def _compute_gip_cf_kernel(profiles):
    """GIP kernel of the rows of profiles as GIP-CF uses it (bandwidth from the mean squared norm), diagonal 0."""
    squared_norms = (profiles ** 2).sum(1)
    inverse_bandwidth = 1.0 / max(squared_norms.mean(), 1e-12)
    kernel = np.exp(-inverse_bandwidth * np.maximum(
        squared_norms[:, None] + squared_norms[None, :] - 2 * profiles @ profiles.T, 0))
    np.fill_diagonal(kernel, 0)
    return kernel


def compute_path_feature_maps(lncrna_disease_adjacency, lncrna_mirna_adjacency, mirna_disease_adjacency,
                              disease_semantic_similarity, lncrna_mirna_jaccard_similarity):
    """(n_lncrnas, n_diseases, 9) path and neighbourhood scores (STACK_FEATURE_NAMES 4 to 12) of every pair."""
    adjacency = lncrna_disease_adjacency
    lncrna_degrees, disease_degrees = adjacency.sum(1), adjacency.sum(0)
    three_path_counts = adjacency @ adjacency.T @ adjacency
    three_path_resource_allocation = ((adjacency * _compute_safe_reciprocals(disease_degrees)[None, :]) @
                                      (adjacency.T * _compute_safe_reciprocals(lncrna_degrees)[None, :]) @ adjacency)
    mirna_degrees = lncrna_mirna_adjacency.sum(0) + mirna_disease_adjacency.sum(1)
    mirna_path_counts = lncrna_mirna_adjacency @ mirna_disease_adjacency
    mirna_path_resource_allocation = ((lncrna_mirna_adjacency * _compute_safe_reciprocals(mirna_degrees)[None, :]) @
                                      mirna_disease_adjacency)
    shared_mirna_lncrna_profile = ((lncrna_mirna_jaccard_similarity @ adjacency) *
                                   _compute_safe_reciprocals(lncrna_mirna_jaccard_similarity.sum(1))[:, None])
    max_semantic_similarity = np.zeros_like(adjacency, dtype=float)
    for lncrna_index in range(adjacency.shape[0]):
        known_disease_indices = np.flatnonzero(adjacency[lncrna_index])
        if len(known_disease_indices):
            max_semantic_similarity[lncrna_index] = disease_semantic_similarity[:, known_disease_indices].max(1)
    mean_semantic_similarity = ((adjacency @ disease_semantic_similarity.T) *
                                _compute_safe_reciprocals(lncrna_degrees)[:, None])
    lncrna_gip_cf_kernel, disease_gip_cf_kernel = _compute_gip_cf_kernel(adjacency), _compute_gip_cf_kernel(adjacency.T)
    gip_cf_lncrna_scores = ((lncrna_gip_cf_kernel @ adjacency) *
                            _compute_safe_reciprocals(lncrna_gip_cf_kernel.sum(1))[:, None])
    gip_cf_disease_scores = ((adjacency @ disease_gip_cf_kernel) *
                             _compute_safe_reciprocals(disease_gip_cf_kernel.sum(0))[None, :])
    return np.stack([np.log1p(three_path_counts), three_path_resource_allocation, np.log1p(mirna_path_counts),
                     mirna_path_resource_allocation, shared_mirna_lncrna_profile, max_semantic_similarity,
                     mean_semantic_similarity, gip_cf_lncrna_scores, gip_cf_disease_scores], -1)


def compute_stack_feature_maps(lncrna_disease_adjacency, disease_semantic_similarity, lncrna_mirna_adjacency,
                               mirna_disease_adjacency, lncrna_mirna_jaccard_similarity, kronrls_sigmas):
    """(n_lncrnas, n_diseases, 13) scores of every pair of the graph, in STACK_FEATURE_NAMES order."""
    kronrls_score_maps = [
        compute_kronrls_scores(compute_psd_eigendecomposition(lncrna_kernel),
                               compute_psd_eigendecomposition(disease_kernel), lncrna_disease_adjacency, sigma)
        for (lncrna_kernel, disease_kernel), sigma in zip(
            build_kronrls_kernel_pairs(lncrna_disease_adjacency, disease_semantic_similarity), kronrls_sigmas)]
    log_lncrna_degrees = np.broadcast_to(np.log1p(lncrna_disease_adjacency.sum(1, keepdims=True)),
                                         lncrna_disease_adjacency.shape)
    log_disease_degrees = np.broadcast_to(np.log1p(lncrna_disease_adjacency.sum(0, keepdims=True)),
                                          lncrna_disease_adjacency.shape)
    return np.concatenate([
        np.stack(kronrls_score_maps + [log_lncrna_degrees, log_disease_degrees], -1),
        compute_path_feature_maps(lncrna_disease_adjacency, lncrna_mirna_adjacency, mirna_disease_adjacency,
                                  disease_semantic_similarity, lncrna_mirna_jaccard_similarity)], -1)


# ------------------------------------------------------------------ features of the pairs
def compute_feature_maps_by_graph(graph_adjacencies, graph, kronrls_sigmas):
    """[(n_lncrnas, n_diseases, 13) per lncRNA-disease adjacency of graph_adjacencies]; the miRNA links and the disease
    semantic similarity come from graph (a HeterogeneousGraph). Identical adjacencies are computed once."""
    disease_semantic_similarity = graph.disease_semantic_similarity.astype(float)
    lncrna_mirna_adjacency = graph.lncrna_mirna_adjacency.astype(float)
    mirna_disease_adjacency = graph.mirna_disease_adjacency.astype(float)
    lncrna_mirna_jaccard_similarity = similarities.compute_lncrna_mirna_jaccard_similarity(lncrna_mirna_adjacency)
    feature_maps_by_adjacency_bytes = {}
    feature_maps_by_graph = []
    for adjacency in graph_adjacencies:
        adjacency_bytes = adjacency.astype(np.uint8).tobytes()
        if adjacency_bytes not in feature_maps_by_adjacency_bytes:
            feature_maps_by_adjacency_bytes[adjacency_bytes] = compute_stack_feature_maps(
                adjacency, disease_semantic_similarity, lncrna_mirna_adjacency, mirna_disease_adjacency,
                lncrna_mirna_jaccard_similarity, kronrls_sigmas)
        feature_maps_by_graph.append(feature_maps_by_adjacency_bytes[adjacency_bytes])
    return feature_maps_by_graph


def build_train_features_by_version(feature_maps_by_graph, graph_indices_by_version, train_pairs, n_lncrnas):
    """(n_train_pairs, n_versions, n_features): each training pair's scores on the graph its version reads
    (graph_indices_by_version (n_train_pairs, n_versions); graph 0 where the version is not available)."""
    lncrna_indices, disease_indices = train_pairs[:, 0], train_pairs[:, 1] - n_lncrnas
    n_pairs, n_versions = graph_indices_by_version.shape
    train_features_by_version = np.zeros((n_pairs, n_versions, feature_maps_by_graph[0].shape[-1]))
    for version_index in range(n_versions):
        for graph_index in np.unique(graph_indices_by_version[:, version_index]):
            pair_mask = graph_indices_by_version[:, version_index] == graph_index
            train_features_by_version[pair_mask, version_index] = feature_maps_by_graph[graph_index][
                lncrna_indices[pair_mask], disease_indices[pair_mask]]
    return train_features_by_version


CONTEXT_STD_OFFSET = 1e-9   # added to the row and column standard deviations: a constant row or column gives z = 0


def build_context_normalized_feature_maps(feature_maps):
    """(n_lncrnas, n_diseases, 3 * n_features) from feature_maps (n_lncrnas, n_diseases, n_features) of one graph: the
    scores, then each score as a z-score within its lncRNA's row (over every disease), then as a z-score within its
    disease's column (over every lncRNA), on the same graph. The z-scores say where a pair stands among its lncRNA's
    candidate diseases and among its disease's candidate lncRNAs (the old repo's context normalisation of SCF-LG). No
    labels are read."""
    row_z_scores = ((feature_maps - feature_maps.mean(1, keepdims=True))
                    / (feature_maps.std(1, keepdims=True) + CONTEXT_STD_OFFSET))
    column_z_scores = ((feature_maps - feature_maps.mean(0, keepdims=True))
                       / (feature_maps.std(0, keepdims=True) + CONTEXT_STD_OFFSET))
    return np.concatenate([feature_maps, row_z_scores, column_z_scores], -1)
