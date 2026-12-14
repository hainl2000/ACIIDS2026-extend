"""Similarity matrices of lncRNAs and diseases computed from a lncRNA-disease graph, and their fusion."""
import numpy as np


def _compute_gip_kernel(profiles):
    """Gaussian interaction-profile kernel of the rows of profiles (n_rows, n_columns), diagonal 0."""
    squared_norms = (profiles ** 2).sum(axis=1)
    inverse_bandwidth = 1.0 / ((1.0 / profiles.shape[0]) * squared_norms.sum())
    kernel = np.exp(-inverse_bandwidth * np.maximum(
        squared_norms[:, None] + squared_norms[None, :] - 2.0 * profiles @ profiles.T, 0.0))
    np.fill_diagonal(kernel, 0)
    return kernel


def compute_lncrna_disease_gip_similarities(lncrna_disease_adjacency):
    """(lncrna_gip_similarity (n_lncrnas, n_lncrnas), disease_gip_similarity (n_diseases, n_diseases)), diagonal 0."""
    profiles = np.asarray(lncrna_disease_adjacency, dtype=np.float64)
    return _compute_gip_kernel(profiles), _compute_gip_kernel(profiles.T)


def compute_pbpa_similarity(disease_semantic_similarity, lncrna_disease_adjacency):
    """lncrna_pbpa_similarity (n_lncrnas, n_lncrnas): PBPA functional similarity of the lncRNAs' disease sets
    (reference loop of data_preprocessing.ipynb; the input of the masked VGAE)."""
    n_lncrnas = lncrna_disease_adjacency.shape[0]
    known_disease_masks = [lncrna_disease_adjacency[lncrna_index] > 0 for lncrna_index in range(n_lncrnas)]
    pbpa_similarity = np.zeros((n_lncrnas, n_lncrnas))
    for first_lncrna_index in range(n_lncrnas):
        for second_lncrna_index in range(first_lncrna_index + 1, n_lncrnas):
            semantic_block = disease_semantic_similarity[known_disease_masks[first_lncrna_index]][
                :, known_disease_masks[second_lncrna_index]]
            if semantic_block.shape[0] == 0 or semantic_block.shape[1] == 0:
                continue
            pbpa_similarity[first_lncrna_index, second_lncrna_index] = \
                pbpa_similarity[second_lncrna_index, first_lncrna_index] = \
                (np.max(semantic_block, axis=0).sum() + np.max(semantic_block, axis=1).sum()) / \
                (semantic_block.shape[0] + semantic_block.shape[1])
    return pbpa_similarity


def compute_vectorized_pbpa_similarity(disease_semantic_similarity, lncrna_disease_adjacency):
    """Vectorised PBPA (equal to compute_pbpa_similarity up to ~1e-15; used for the KronRLS kernels of every graph)."""
    n_lncrnas = lncrna_disease_adjacency.shape[0]
    best_similarity_to_known_diseases = np.zeros((n_lncrnas, disease_semantic_similarity.shape[1]))
    for lncrna_index in range(n_lncrnas):
        known_disease_indices = np.flatnonzero(lncrna_disease_adjacency[lncrna_index])
        if len(known_disease_indices):
            best_similarity_to_known_diseases[lncrna_index] = disease_semantic_similarity[known_disease_indices].max(0)
    summed_best_similarities = best_similarity_to_known_diseases @ lncrna_disease_adjacency.T
    lncrna_degrees = lncrna_disease_adjacency.sum(1)
    degree_sums = lncrna_degrees[:, None] + lncrna_degrees[None, :]
    pbpa_similarity = np.divide(summed_best_similarities + summed_best_similarities.T, degree_sums,
                                out=np.zeros_like(summed_best_similarities),
                                where=(lncrna_degrees[:, None] > 0) & (lncrna_degrees[None, :] > 0))
    np.fill_diagonal(pbpa_similarity, 0)
    return pbpa_similarity


def fuse_similarities(first_similarity, second_similarity):
    """One similarity view per entity type: (first + second) symmetrised, divided by its maximum, diagonal 0."""
    fused_similarity = np.asarray(first_similarity, dtype=np.float64) + np.asarray(second_similarity, dtype=np.float64)
    fused_similarity = (fused_similarity + fused_similarity.T) / 2.0
    fused_similarity = fused_similarity / fused_similarity.max()
    np.fill_diagonal(fused_similarity, 0)
    return fused_similarity


def compute_lncrna_mirna_jaccard_similarity(lncrna_mirna_adjacency):
    """(n_lncrnas, n_lncrnas) Jaccard similarity of the lncRNAs' miRNA sets, diagonal 0."""
    binary_adjacency = (lncrna_mirna_adjacency > 0).astype(float)
    shared_mirna_counts = binary_adjacency @ binary_adjacency.T
    union_mirna_counts = (binary_adjacency.sum(1)[:, None] + binary_adjacency.sum(1)[None, :] - shared_mirna_counts)
    jaccard_similarity = np.divide(shared_mirna_counts, union_mirna_counts, out=np.zeros_like(shared_mirna_counts),
                                   where=union_mirna_counts > 0)
    np.fill_diagonal(jaccard_similarity, 0)
    return jaccard_similarity
