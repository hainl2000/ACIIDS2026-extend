"""Leaf split ("P2x") of a lncRNA-disease dataset with uniform, degree-matched and heuristic test negatives.

Port of `build_leaf` and `heuristic_negatives` of the old repo's build_eval_splits.py (renamed only; the random draws
come in the same order, so the old splits are rebuilt bit for bit, see published_baselines/build_paper_dataset_splits.py
--check-old-splits).

The most specific positives of each lncRNA ("leaves": no other positive of the lncRNA lies below them in the Disease
Ontology) are dealt into folds. A fold's training positives are its training leaves plus their Disease-Ontology
ancestors; its test positives are every positive not derivable from them, so no test positive is implied by a training
one. With is_closed_under_ontology (Fu-type labels, propagated to ancestors) the labels are first completed by the
true-path rule; without it (direct annotations) the labels are kept, the training positives are the training leaves
plus their LABELLED ancestors, and the unlabelled ancestors of training leaves are excluded from the test negatives.
Test negatives (U, D, H) never lie below a training leaf of the same lncRNA ("free" pairs: a hierarchy-aware model
would get them for free). Diseases without a Disease-Ontology id have no ancestors: each of their positives is a leaf.

Negatives, each 1:1 with the positives they go with:
  uniform         unknown pairs drawn at random; test ones avoid the fold's free pairs, training ones the test ones.
  degree_matched  one (lncRNA, disease') per positive, disease' drawn with probability proportional to its degree among
                  the diseases not linked to the lncRNA (aligned with positive_pairs; inherits its positive's test fold).
  heuristic       test only: one per test positive, from the top HEURISTIC_TOP_RATE of the lncRNA's candidate diseases
                  under one of three training-graph heuristics used in turn (3-path, miRNA path, semantic similarity to
                  the lncRNA's training diseases); degree rule if none is informative (heuristic id 3).
"""
import json
from dataclasses import dataclass

import networkx as nx
import numpy as np
from scipy.stats import rankdata

import config

N_LEAF_SPLIT_FOLDS = 5
LEAF_SPLIT_VALIDATION_RATE = 0.1        # validation = whole training leaves holding this share of them
HEURISTIC_TOP_RATE = 0.10
HEURISTIC_NAMES = ("3-path", "miRNA-path", "semantic", "degree fallback")


@dataclass
class LeafSplit:
    """Arrays of one leaf split, as written to <split>/index/ (pairs as node ids: disease node id = n_lncrnas + disease
    index).

    completed_lncrna_disease_adjacency: (n_lncrnas, n_diseases) int 0/1, the labels after the true-path completion
    positive_pairs, negative_pairs: (n, 2) every positive / every non-positive pair, row-major
    positive_fold_indices, negative_fold_indices: per fold {"train": rows, "test": rows} of positive_pairs /
      negative_pairs (uniform negatives)
    degree_matched_negative_pairs: (n_positives, 2), aligned with positive_pairs
    heuristic_negative_pairs_by_fold: per fold (n_test_positives, 3): lncRNA node id, disease node id, heuristic id
    validation_groups: per fold {"pos_pairs": (n, 2) node ids, "lnc": None} (the old file format)
    leaf_pairs_with_fold: (n_leaves, 3): lncRNA node id, disease node id, fold index
    implicit_positive_pairs: (n, 2) node ids of the labels added by the true-path completion
    split_report: per-fold counts, heuristic shares and rule AUCs (index/split_report.json)"""
    completed_lncrna_disease_adjacency: np.ndarray
    positive_pairs: np.ndarray
    negative_pairs: np.ndarray
    positive_fold_indices: list
    negative_fold_indices: list
    degree_matched_negative_pairs: np.ndarray
    heuristic_negative_pairs_by_fold: list
    validation_groups: list
    leaf_pairs_with_fold: np.ndarray
    implicit_positive_pairs: np.ndarray
    split_report: dict


def build_disease_ancestor_matrix_from_doids(disease_doids, disease_ontology_graph):
    """(n_diseases, n_diseases): 1.0 at [j, k] when the DOID of disease k is an is_a ancestor of the DOID of disease j.
    disease_doids may hold None (a disease without a DOID: no ancestor, no descendant) and repeated DOIDs (two diseases
    on one DOID are not ancestors of each other). Equal to disease_ontology.build_disease_ancestor_matrix when every
    disease has its own DOID."""
    is_a_graph = nx.DiGraph([(child_name, parent_name) for child_name, parent_name, relation
                             in disease_ontology_graph.edges(keys=True) if relation == "is_a"])
    disease_indices_by_doid = {}
    for disease_index, disease_doid in enumerate(disease_doids):
        if disease_doid is not None:
            disease_indices_by_doid.setdefault(disease_doid, []).append(disease_index)
    disease_ancestor_matrix = np.zeros((len(disease_doids), len(disease_doids)))
    for disease_index, disease_doid in enumerate(disease_doids):
        if disease_doid is None or disease_doid not in is_a_graph:
            continue
        for ancestor_doid in nx.descendants(is_a_graph, disease_doid):
            for ancestor_index in disease_indices_by_doid.get(ancestor_doid, ()):
                disease_ancestor_matrix[disease_index, ancestor_index] = 1.0
    return disease_ancestor_matrix


def compute_rank_auc(labels, scores):
    """ROC AUC from ranks (ties get the mean rank)."""
    ranks = rankdata(scores)
    n_positives = labels.sum()
    return (ranks[labels == 1].sum() - n_positives * (n_positives + 1) / 2) / (n_positives * (len(labels) - n_positives))


def _compute_max_semantic_similarity_to_known_diseases(lncrna_disease_adjacency, disease_semantic_similarity):
    """(n_lncrnas, n_diseases): for each lncRNA, the highest semantic similarity of a disease to its known diseases."""
    max_semantic_similarity = np.zeros(lncrna_disease_adjacency.shape, dtype=float)
    for lncrna_index in range(lncrna_disease_adjacency.shape[0]):
        known_disease_indices = np.flatnonzero(lncrna_disease_adjacency[lncrna_index])
        if len(known_disease_indices):
            max_semantic_similarity[lncrna_index] = disease_semantic_similarity[:, known_disease_indices].max(1)
    return max_semantic_similarity


def draw_heuristic_negative_pairs(lncrna_disease_adjacency, training_lncrna_disease_adjacency, lncrna_mirna_adjacency,
                                  mirna_disease_adjacency, disease_semantic_similarity, test_positive_pairs, rng,
                                  drawable_pair_mask=None):
    """(n_test_positives, 3) int: lncRNA index, disease index, heuristic id (index into HEURISTIC_NAMES). One hard
    negative per test positive (pairs as indices, not node ids). drawable_pair_mask (optional, (n_lncrnas, n_diseases)
    bool): the pairs that may be drawn (the leaf split excludes the free pairs)."""
    heuristic_scores = [(training_lncrna_disease_adjacency @ training_lncrna_disease_adjacency.T
                         @ training_lncrna_disease_adjacency).astype(float),
                        lncrna_mirna_adjacency @ mirna_disease_adjacency,
                        _compute_max_semantic_similarity_to_known_diseases(training_lncrna_disease_adjacency,
                                                                           disease_semantic_similarity)]
    n_diseases = lncrna_disease_adjacency.shape[1]
    disease_degrees, used_pair_mask = lncrna_disease_adjacency.sum(0), lncrna_disease_adjacency > 0
    heuristic_negative_rows = []
    for test_index, (lncrna_index, _) in enumerate(test_positive_pairs):
        drawable_disease_mask = (np.ones(n_diseases, dtype=bool) if drawable_pair_mask is None
                                 else drawable_pair_mask[lncrna_index])
        candidate_disease_mask = ~used_pair_mask[lncrna_index] & drawable_disease_mask
        if not candidate_disease_mask.any():        # lncRNA linked to > half of the diseases: repeats unavoidable
            candidate_disease_mask = (lncrna_disease_adjacency[lncrna_index] == 0) & drawable_disease_mask
        drawn = None
        for turn in range(3):
            heuristic_index = (test_index + turn) % 3
            candidate_scores = np.where(candidate_disease_mask, heuristic_scores[heuristic_index][lncrna_index], 0.0)
            informative_disease_indices = np.flatnonzero(candidate_scores > 0)
            if len(informative_disease_indices):
                top_disease_indices = informative_disease_indices[np.argsort(-candidate_scores[
                    informative_disease_indices])][:max(1, int(np.ceil(HEURISTIC_TOP_RATE *
                                                                       candidate_disease_mask.sum())))]
                drawn = (rng.choice(top_disease_indices), heuristic_index)
                break
        if drawn is None:
            disease_weights = (disease_degrees * candidate_disease_mask
                               if (disease_degrees * candidate_disease_mask).sum() > 0
                               else candidate_disease_mask.astype(float))
            drawn = (rng.choice(n_diseases, p=disease_weights / disease_weights.sum()), 3)
        used_pair_mask[lncrna_index, drawn[0]] = True
        heuristic_negative_rows.append((lncrna_index, drawn[0], drawn[1]))
    return np.array(heuristic_negative_rows)


def build_leaf_split(lncrna_disease_adjacency, disease_ancestor_matrix, lncrna_mirna_adjacency, mirna_disease_adjacency,
                     disease_semantic_similarity, is_closed_under_ontology):
    """LeafSplit of one dataset (see the module docstring).

    lncrna_disease_adjacency: (n_lncrnas, n_diseases) 0/1 labels as given; disease_ancestor_matrix: (n_diseases,
    n_diseases), [j, k] = 1 when k is an ancestor of j; lncrna_mirna_adjacency (n_lncrnas, n_mirnas) and
    mirna_disease_adjacency (n_mirnas, n_diseases) feed the miRNA-path heuristic (all-zero for a dataset without
    miRNAs); disease_semantic_similarity (n_diseases, n_diseases) feeds the semantic heuristic."""
    rng = np.random.default_rng(config.BASE_SEED)
    labelled_adjacency = np.asarray(lncrna_disease_adjacency).astype(int)
    n_lncrnas, n_diseases = labelled_adjacency.shape
    implicit_positive_mask = (labelled_adjacency == 0) & ((labelled_adjacency @ disease_ancestor_matrix) > 0)
    if not is_closed_under_ontology:
        implicit_positive_mask[:] = False
    completed_adjacency = np.maximum(labelled_adjacency, implicit_positive_mask).astype(int)
    positive_pair_indices = np.argwhere(completed_adjacency == 1)          # row-major, as the old preprocessing
    positive_row_by_cell = -np.ones(completed_adjacency.shape, dtype=int)
    positive_row_by_cell[positive_pair_indices[:, 0], positive_pair_indices[:, 1]] = np.arange(len(positive_pair_indices))
    leaf_pair_indices = np.argwhere((completed_adjacency == 1) & ((completed_adjacency @ disease_ancestor_matrix) == 0))
    leaf_fold_indices = np.empty(len(leaf_pair_indices), dtype=int)
    leaf_fold_indices[rng.permutation(len(leaf_pair_indices))] = np.arange(len(leaf_pair_indices)) % N_LEAF_SPLIT_FOLDS

    def build_indicator_matrix(pair_indices):
        indicator_matrix = np.zeros(completed_adjacency.shape)
        indicator_matrix[pair_indices[:, 0], pair_indices[:, 1]] = 1.0
        return indicator_matrix

    def build_ancestor_closure(pair_indices):
        """The pairs plus every Disease-Ontology ancestor of their disease (same lncRNA), as a 0/1 float matrix."""
        indicator_matrix = build_indicator_matrix(pair_indices)
        return np.maximum(indicator_matrix, (indicator_matrix @ disease_ancestor_matrix) > 0)

    def convert_to_node_ids(pair_indices):
        return np.column_stack([pair_indices[:, 0], pair_indices[:, 1] + n_lncrnas])

    positive_fold_indices, validation_groups, free_pair_masks, training_adjacencies = [], [], [], []
    for fold_index in range(N_LEAF_SPLIT_FOLDS):
        training_leaf_rows = np.flatnonzero(leaf_fold_indices != fold_index)
        training_adjacency = build_ancestor_closure(leaf_pair_indices[training_leaf_rows])
        if not is_closed_under_ontology:
            training_adjacency = training_adjacency * (completed_adjacency > 0)     # labelled ancestors only
        positive_fold_indices.append({
            "train": np.sort(positive_row_by_cell[(completed_adjacency == 1) & (training_adjacency > 0)]),
            "test": np.sort(positive_row_by_cell[(completed_adjacency == 1) & (training_adjacency == 0)])})
        free_pair_mask = (build_indicator_matrix(leaf_pair_indices[training_leaf_rows]) @ disease_ancestor_matrix.T) > 0
        if not is_closed_under_ontology:
            free_pair_mask |= (((build_indicator_matrix(leaf_pair_indices[training_leaf_rows]) @ disease_ancestor_matrix)
                                > 0) & (completed_adjacency == 0))      # unlabelled ancestor of a training leaf
        free_pair_masks.append(free_pair_mask)
        training_adjacencies.append(training_adjacency)
        validation_rng = np.random.default_rng(config.BASE_SEED + 1000 + fold_index)
        validation_leaf_rows = validation_rng.permutation(training_leaf_rows)[
            :int(round(LEAF_SPLIT_VALIDATION_RATE * len(training_leaf_rows)))]
        fit_adjacency = build_ancestor_closure(leaf_pair_indices[np.setdiff1d(training_leaf_rows, validation_leaf_rows)])
        validation_groups.append({"pos_pairs": convert_to_node_ids(np.argwhere((training_adjacency > 0) &
                                                                               (fit_adjacency == 0))),
                                  "lnc": None})
    test_fold_index_by_positive = -np.ones(len(positive_pair_indices), dtype=int)
    for fold_index in range(N_LEAF_SPLIT_FOLDS):
        test_fold_index_by_positive[positive_fold_indices[fold_index]["test"]] = fold_index

    negative_pair_indices = np.argwhere(completed_adjacency == 0)
    negative_fold_indices = []
    for fold_index in range(N_LEAF_SPLIT_FOLDS):
        is_drawable_test_negative = ~free_pair_masks[fold_index][negative_pair_indices[:, 0],
                                                                 negative_pair_indices[:, 1]]
        test_negative_rows = rng.choice(np.flatnonzero(is_drawable_test_negative),
                                        len(positive_fold_indices[fold_index]["test"]), replace=False)
        remaining_negative_rows = np.setdiff1d(np.arange(len(negative_pair_indices)), test_negative_rows)
        negative_fold_indices.append({
            "train": np.sort(rng.choice(remaining_negative_rows, len(positive_fold_indices[fold_index]["train"]),
                                        replace=False)),
            "test": np.sort(test_negative_rows)})
    disease_degrees, used_pair_mask = completed_adjacency.sum(0), completed_adjacency > 0
    degree_matched_negative_indices = np.empty_like(positive_pair_indices)
    for positive_row, (lncrna_index, _) in enumerate(positive_pair_indices):
        test_fold_index = test_fold_index_by_positive[positive_row]
        drawable_disease_mask = (~free_pair_masks[test_fold_index][lncrna_index] if test_fold_index >= 0
                                 else np.ones(n_diseases, dtype=bool))
        for disease_weights in (disease_degrees * ~used_pair_mask[lncrna_index] * drawable_disease_mask,
                                (~used_pair_mask[lncrna_index] & drawable_disease_mask).astype(float),
                                disease_degrees * (completed_adjacency[lncrna_index] == 0) * drawable_disease_mask,
                                ((completed_adjacency[lncrna_index] == 0) & drawable_disease_mask).astype(float)):
            if disease_weights.sum() > 0:
                break
        disease_index = rng.choice(n_diseases, p=disease_weights / disease_weights.sum())
        used_pair_mask[lncrna_index, disease_index] = True
        degree_matched_negative_indices[positive_row] = (lncrna_index, disease_index)

    split_report = {"implicit_added": int(implicit_positive_mask.sum()), "leaves": int(len(leaf_pair_indices)),
                    "folds": []}
    mirna_path_counts = lncrna_mirna_adjacency @ mirna_disease_adjacency
    is_leaf_cell = np.zeros(completed_adjacency.shape, dtype=bool)
    is_leaf_cell[leaf_pair_indices[:, 0], leaf_pair_indices[:, 1]] = True
    heuristic_negative_pairs_by_fold = []
    for fold_index in range(N_LEAF_SPLIT_FOLDS):
        test_rows, train_rows = positive_fold_indices[fold_index]["test"], positive_fold_indices[fold_index]["train"]
        training_adjacency, free_pair_mask = training_adjacencies[fold_index], free_pair_masks[fold_index]
        heuristic_negative_rows = draw_heuristic_negative_pairs(
            completed_adjacency, training_adjacency.astype(int), lncrna_mirna_adjacency, mirna_disease_adjacency,
            disease_semantic_similarity, positive_pair_indices[test_rows], rng, drawable_pair_mask=~free_pair_mask)
        heuristic_negative_pairs_by_fold.append(np.column_stack([heuristic_negative_rows[:, 0],
                                                                 heuristic_negative_rows[:, 1] + n_lncrnas,
                                                                 heuristic_negative_rows[:, 2]]))
        test_positive_indices = positive_pair_indices[test_rows]
        assert ((training_adjacency @ disease_ancestor_matrix) > 0)[test_positive_indices[:, 0],
                                                                     test_positive_indices[:, 1]].sum() == 0, \
            "a test positive is implied by a training positive"
        assert training_adjacency[test_positive_indices[:, 0], test_positive_indices[:, 1]].sum() == 0
        assert training_adjacency[positive_pair_indices[train_rows, 0], positive_pair_indices[train_rows, 1]].min() == 1
        test_negative_indices_by_type = {
            "U": negative_pair_indices[negative_fold_indices[fold_index]["test"]],
            "D": degree_matched_negative_indices[test_rows],
            "H": heuristic_negative_rows[:, :2]}
        for test_negative_indices in test_negative_indices_by_type.values():
            assert completed_adjacency[test_negative_indices[:, 0], test_negative_indices[:, 1]].sum() == 0, \
                "a negative is a known association"
            assert free_pair_mask[test_negative_indices[:, 0], test_negative_indices[:, 1]].sum() == 0, \
                "a test negative lies below a training leaf"
        three_path_counts = training_adjacency @ training_adjacency.T @ training_adjacency
        max_semantic_similarity = _compute_max_semantic_similarity_to_known_diseases(training_adjacency,
                                                                                     disease_semantic_similarity)
        log_lncrna_degrees, log_disease_degrees = np.log1p(training_adjacency.sum(1)), np.log1p(training_adjacency.sum(0))
        rule_score_maps = {"degree": log_lncrna_degrees[:, None] + log_disease_degrees[None, :],
                           "3-path": three_path_counts, "miRNA-path": mirna_path_counts,
                           "semantic": max_semantic_similarity}
        fold_report = {"fold": fold_index + 1, "test_pos": int(len(test_rows)),
                       "test_leaves": int(is_leaf_cell[test_positive_indices[:, 0], test_positive_indices[:, 1]].sum()),
                       "train_pos": int(len(train_rows)), "free_share": float(free_pair_mask[completed_adjacency == 0].mean()),
                       "H_heuristic_share": {heuristic_name: float((heuristic_negative_rows[:, 2] == heuristic_id).mean())
                                             for heuristic_id, heuristic_name in enumerate(HEURISTIC_NAMES)}}
        for test_set_label, test_negative_indices in test_negative_indices_by_type.items():
            test_pair_indices = np.vstack([test_positive_indices, test_negative_indices])
            test_labels = np.r_[np.ones(len(test_positive_indices)), np.zeros(len(test_negative_indices))]
            fold_report[f"rule_auc_{test_set_label}"] = {
                rule_name: float(compute_rank_auc(test_labels, score_map[test_pair_indices[:, 0], test_pair_indices[:, 1]]))
                for rule_name, score_map in rule_score_maps.items()}
        split_report["folds"].append(fold_report)
    return LeafSplit(
        completed_lncrna_disease_adjacency=completed_adjacency,
        positive_pairs=convert_to_node_ids(positive_pair_indices),
        negative_pairs=convert_to_node_ids(negative_pair_indices),
        positive_fold_indices=positive_fold_indices,
        negative_fold_indices=negative_fold_indices,
        degree_matched_negative_pairs=convert_to_node_ids(degree_matched_negative_indices),
        heuristic_negative_pairs_by_fold=heuristic_negative_pairs_by_fold,
        validation_groups=validation_groups,
        leaf_pairs_with_fold=np.column_stack([convert_to_node_ids(leaf_pair_indices), leaf_fold_indices]),
        implicit_positive_pairs=convert_to_node_ids(np.argwhere(implicit_positive_mask)),
        split_report=split_report)


def write_leaf_split_index(leaf_split, index_dir):
    """Write a LeafSplit to index_dir with the file names of the old build chain (read by dataset_files.py)."""
    np.save(f"{index_dir}/positive_ij.npy", leaf_split.positive_pairs)
    np.save(f"{index_dir}/negative_ij.npy", leaf_split.negative_pairs)
    np.save(f"{index_dir}/positive5foldsidx.npy", np.array(leaf_split.positive_fold_indices), allow_pickle=True)
    np.save(f"{index_dir}/negative5foldsidx.npy", np.array(leaf_split.negative_fold_indices), allow_pickle=True)
    np.save(f"{index_dir}/negD_ij.npy", leaf_split.degree_matched_negative_pairs)
    np.save(f"{index_dir}/val5foldsidx.npy", np.array(leaf_split.validation_groups, dtype=object), allow_pickle=True)
    np.save(f"{index_dir}/leaves.npy", leaf_split.leaf_pairs_with_fold)
    np.save(f"{index_dir}/implicit_added.npy", leaf_split.implicit_positive_pairs)
    for fold_index, heuristic_negative_pairs in enumerate(leaf_split.heuristic_negative_pairs_by_fold):
        np.save(f"{index_dir}/negH_fold{fold_index + 1}.npy", heuristic_negative_pairs)
    with open(f"{index_dir}/split_report.json", "w") as report_file:
        json.dump(leaf_split.split_report, report_file, indent=1)
