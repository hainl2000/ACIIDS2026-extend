"""Files of a split and the pairs and graph of one fold.

<DATASET_DIR>/<split_name>/ (built by the old repo's data build chain; the file names are kept as built):
  interaction/         lnc_di.csv, lnc_mi.csv, mi_di.csv: 0/1 association matrices (index column "0"; the columns of
                       lnc_di.csv are the disease names, DOID ids)
  index/               positive_ij.npy, negative_ij.npy: pairs as node ids (disease node id = n_lncrnas + disease
                       index); positive5foldsidx.npy, negative5foldsidx.npy: per fold {"train", "test"} row indices;
                       optional val5foldsidx.npy (group-aware validation), negD_ij.npy (degree-matched negatives aligned
                       with positive_ij.npy), negH_fold<k>.npy (heuristic test negatives; the first two columns are
                       the pair)
  multi_similarities/  di_semantic_similarity.npy, mi_func_similarity.npy, mi_gip_similarity.npy (fold-independent)

Test negatives of another scheme (negative_ratio_ablation/test_negative_schemes.py: more negatives per test positive,
another heuristic top rate): with the environment variable ACIIDS_TEST_NEGATIVE_DIR set, build_pairs_by_set reads the
test negatives of every test set from <ACIIDS_TEST_NEGATIVE_DIR>/<split_name>_fold<k>.npz instead; the training pairs
and the test positives do not change.
"""
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

import config
import seeds
import similarities

TEST_NEGATIVE_DIR_VARIABLE = "ACIIDS_TEST_NEGATIVE_DIR"


@dataclass
class HeterogeneousGraph:
    """Matrices of one lncRNA / disease / miRNA graph. Adjacencies are float64 0/1:
    lncrna_disease_adjacency (n_lncrnas, n_diseases), lncrna_mirna_adjacency (n_lncrnas, n_mirnas),
    mirna_disease_adjacency (n_mirnas, n_diseases). The lncRNA PBPA and GIP and the disease GIP similarities are
    computed from lncrna_disease_adjacency; the disease semantic and the miRNA similarities are fixed."""
    lncrna_disease_adjacency: np.ndarray
    lncrna_mirna_adjacency: np.ndarray
    mirna_disease_adjacency: np.ndarray
    lncrna_pbpa_similarity: np.ndarray
    lncrna_gip_similarity: np.ndarray
    disease_semantic_similarity: np.ndarray
    disease_gip_similarity: np.ndarray
    mirna_functional_similarity: np.ndarray
    mirna_gip_similarity: np.ndarray


@dataclass
class FoldPairs:
    """Pairs (node ids, (n_pairs, 2)) of one fold; positive_fold_indices = the content of positive5foldsidx.npy."""
    positive_fold_indices: np.ndarray
    train_positive_pairs: np.ndarray
    train_uniform_negative_pairs: np.ndarray
    test_positive_pairs: np.ndarray
    test_uniform_negative_pairs: np.ndarray


def _split_dir(split_name):
    return f"{config.DATASET_DIR}/{split_name}"


def _read_interaction_csv(split_name, file_stem):
    return pd.read_csv(f"{_split_dir(split_name)}/interaction/{file_stem}.csv", index_col="0")


def load_association_matrices(split_name):
    """(lncrna_disease_adjacency, lncrna_mirna_adjacency, mirna_disease_adjacency), float64, every known link."""
    return tuple(np.asarray(_read_interaction_csv(split_name, file_stem).values, dtype=np.float64)
                 for file_stem in ("lnc_di", "lnc_mi", "mi_di"))


def load_disease_names(split_name):
    """Disease names (DOID ids) in the column order of the lncRNA-disease matrix."""
    return list(_read_interaction_csv(split_name, "lnc_di").columns)


def load_lncrna_names(split_name):
    """lncRNA names in the row order of the lncRNA-disease matrix."""
    return [str(lncrna_name) for lncrna_name in _read_interaction_csv(split_name, "lnc_di").index]


def has_disease_doid_table(split_name):
    """True for a split of a published dataset (data/paper_datasets): its basic/disease.csv has the columns name, doid,
    doid_mapping_rule, and its lnc_di.csv columns are the published (MeSH) names, not DOIDs."""
    with open(f"{_split_dir(split_name)}/basic/disease.csv") as disease_file:
        return disease_file.readline().strip().startswith("name,doid")


def load_disease_doids(split_name):
    """DOID or None per disease, in the column order of the lncRNA-disease matrix, from basic/disease.csv of a split of
    a published dataset (see has_disease_doid_table)."""
    disease_table = pd.read_csv(f"{_split_dir(split_name)}/basic/disease.csv")
    return [disease_doid if isinstance(disease_doid, str) else None for disease_doid in disease_table["doid"]]


def load_n_folds(split_name):
    return len(np.load(f"{_split_dir(split_name)}/index/positive5foldsidx.npy", allow_pickle=True))


def load_positive_pairs(split_name):
    """(n_positives, 2) node ids of index/positive_ij.npy: every known lncRNA-disease link of the split."""
    return np.load(f"{_split_dir(split_name)}/index/positive_ij.npy")


def load_fold_pairs(split_name, fold_index):
    index_dir = f"{_split_dir(split_name)}/index"
    positive_fold_indices = np.load(f"{index_dir}/positive5foldsidx.npy", allow_pickle=True)
    negative_fold_indices = np.load(f"{index_dir}/negative5foldsidx.npy", allow_pickle=True)
    positive_pairs, negative_pairs = np.load(f"{index_dir}/positive_ij.npy"), np.load(f"{index_dir}/negative_ij.npy")
    return FoldPairs(positive_fold_indices=positive_fold_indices,
                     train_positive_pairs=positive_pairs[positive_fold_indices[fold_index]["train"]],
                     train_uniform_negative_pairs=negative_pairs[negative_fold_indices[fold_index]["train"]],
                     test_positive_pairs=positive_pairs[positive_fold_indices[fold_index]["test"]],
                     test_uniform_negative_pairs=negative_pairs[negative_fold_indices[fold_index]["test"]])


def load_degree_matched_negative_pairs(split_name):
    """(n_positives, 2) node ids, one degree-matched negative per row of positive_ij.npy: same lncRNA, a disease drawn
    with probability proportional to its degree among the diseases not linked to the lncRNA. Read from
    index/negD_ij.npy when the split provides it."""
    path = f"{_split_dir(split_name)}/index/negD_ij.npy"
    if os.path.exists(path):
        return np.load(path)
    return _draw_degree_matched_negative_pairs(split_name)


def _draw_degree_matched_negative_pairs(split_name):
    lncrna_disease_adjacency = load_association_matrices(split_name)[0]
    n_lncrnas, n_diseases = lncrna_disease_adjacency.shape
    positive_pairs = np.load(f"{_split_dir(split_name)}/index/positive_ij.npy")
    disease_degrees = lncrna_disease_adjacency.sum(0)
    used_cell_mask, unlinked_cell_mask = lncrna_disease_adjacency > 0, lncrna_disease_adjacency == 0
    rng = np.random.default_rng(seeds.compute_degree_matched_negative_seed())
    negative_pairs = np.empty_like(positive_pairs)
    for pair_index, (lncrna_index, _) in enumerate(positive_pairs):
        disease_weights = disease_degrees * ~used_cell_mask[lncrna_index]
        if disease_weights.sum() == 0:
            disease_weights = (~used_cell_mask[lncrna_index]).astype(float)
        if disease_weights.sum() == 0:
            disease_weights = disease_degrees * unlinked_cell_mask[lncrna_index]
        if disease_weights.sum() == 0:
            disease_weights = unlinked_cell_mask[lncrna_index].astype(float)
        disease_index = rng.choice(n_diseases, p=disease_weights / disease_weights.sum())
        used_cell_mask[lncrna_index, disease_index] = True
        negative_pairs[pair_index] = (lncrna_index, disease_index + n_lncrnas)
    return negative_pairs


def _split_off_validation_pairs(train_positive_pairs, train_negative_pairs, split_name, fold_index):
    """(fit_positive_pairs, fit_negative_pairs, validation_positive_pairs, validation_negative_pairs), as the old
    protocol's validation split: the fold's groups of index/val5foldsidx.npy when present (validation negatives = every
    negative of a validation lncRNA, or a random VALIDATION_RATE of them), else a random VALIDATION_RATE of the
    positives and of the negatives."""
    seed = seeds.compute_validation_split_seed(fold_index)
    path = f"{_split_dir(split_name)}/index/val5foldsidx.npy"
    if os.path.exists(path):
        validation_groups = np.load(path, allow_pickle=True)[fold_index]
        validation_pair_tuples = {tuple(pair) for pair in validation_groups["pos_pairs"]}
        validation_positive_mask = np.array([tuple(pair) in validation_pair_tuples for pair in train_positive_pairs],
                                            dtype=bool)
        if validation_groups["lnc"] is not None:
            validation_negative_mask = np.isin(train_negative_pairs[:, 0], validation_groups["lnc"])
        else:
            validation_negative_mask = np.zeros(len(train_negative_pairs), dtype=bool)
            n_validation_negatives = int(round(config.VALIDATION_RATE * len(train_negative_pairs)))
            validation_negative_mask[np.random.default_rng(seed).permutation(len(train_negative_pairs))[
                :n_validation_negatives]] = True
        return (train_positive_pairs[~validation_positive_mask], train_negative_pairs[~validation_negative_mask],
                train_positive_pairs[validation_positive_mask], train_negative_pairs[validation_negative_mask])
    rng = np.random.default_rng(seed)
    fit_and_validation_parts = []
    for pairs in (train_positive_pairs, train_negative_pairs):
        permutation = rng.permutation(len(pairs))
        n_validation_pairs = int(round(config.VALIDATION_RATE * len(pairs)))
        fit_and_validation_parts.append((pairs[permutation[n_validation_pairs:]], pairs[permutation[:n_validation_pairs]]))
    (fit_positive_pairs, validation_positive_pairs), (fit_negative_pairs, validation_negative_pairs) = \
        fit_and_validation_parts
    return fit_positive_pairs, fit_negative_pairs, validation_positive_pairs, validation_negative_pairs


def build_pairs_by_set(split_name, fold_index, degree_matched_negative_pairs):
    """(pairs_by_set, labels_by_set) of one fold, without a validation set. Pairs are node ids (n_pairs, 2); labels
    are 1.0 / 0.0.

    "train": every training pair, in the order of the reported runs: fit positives, fit uniform negatives, fit
      degree-matched negatives, then the positives, uniform and degree-matched negatives the old protocol held out for
      validation (now training pairs). The order sets each negative's random chunk and the batches.
    "test_uniform", "test_degree_matched": the test positives, then as many uniform / degree-matched negatives.
    "test_heuristic", "test_mixed" (splits with index/negH_fold<k>.npy): heuristic negatives; mixed = 1/3 each of the
      uniform, degree-matched and heuristic negatives."""
    fold_pairs = load_fold_pairs(split_name, fold_index)
    fold_row_indices = fold_pairs.positive_fold_indices[fold_index]
    fit_positive_pairs, fit_uniform_negative_pairs, validation_positive_pairs, validation_uniform_negative_pairs = \
        _split_off_validation_pairs(fold_pairs.train_positive_pairs, fold_pairs.train_uniform_negative_pairs,
                                    split_name, fold_index)
    _, fit_degree_matched_negative_pairs, _, validation_degree_matched_negative_pairs = _split_off_validation_pairs(
        fold_pairs.train_positive_pairs, degree_matched_negative_pairs[fold_row_indices["train"]], split_name,
        fold_index)
    pairs_by_set = {"train": np.vstack([fit_positive_pairs, fit_uniform_negative_pairs,
                                        fit_degree_matched_negative_pairs, validation_positive_pairs,
                                        validation_uniform_negative_pairs, validation_degree_matched_negative_pairs])}
    labels_by_set = {"train": np.r_[np.ones(len(fit_positive_pairs)),
                                    np.zeros(len(fit_uniform_negative_pairs) + len(fit_degree_matched_negative_pairs)),
                                    np.ones(len(validation_positive_pairs)),
                                    np.zeros(len(validation_uniform_negative_pairs) +
                                             len(validation_degree_matched_negative_pairs))]}
    test_negative_pairs_by_set = {"test_uniform": fold_pairs.test_uniform_negative_pairs,
                                  "test_degree_matched": degree_matched_negative_pairs[fold_row_indices["test"]]}
    heuristic_path = f"{_split_dir(split_name)}/index/negH_fold{fold_index + 1}.npy"
    if os.path.exists(heuristic_path):
        test_negative_pairs_by_set["test_heuristic"] = np.load(heuristic_path)[:, :2]
        rng = np.random.default_rng(seeds.compute_mixed_negative_seed(fold_index))
        n_test_positives = len(fold_pairs.test_positive_pairs)
        n_negatives_by_type = [n_test_positives // 3 + (1 if i < n_test_positives % 3 else 0) for i in range(3)]
        test_negative_pairs_by_set["test_mixed"] = np.vstack([
            negative_pairs[rng.choice(len(negative_pairs), n_negatives, replace=False)]
            for negative_pairs, n_negatives in zip(
                [test_negative_pairs_by_set[name] for name in ("test_uniform", "test_degree_matched", "test_heuristic")],
                n_negatives_by_type)])
    scheme_negative_pairs_by_set = load_scheme_test_negative_pairs(split_name, fold_index)
    if scheme_negative_pairs_by_set is not None:
        test_negative_pairs_by_set = scheme_negative_pairs_by_set
    for set_name, negative_pairs in test_negative_pairs_by_set.items():
        pairs_by_set[set_name] = np.vstack([fold_pairs.test_positive_pairs, negative_pairs])
        labels_by_set[set_name] = np.r_[np.ones(len(fold_pairs.test_positive_pairs)), np.zeros(len(negative_pairs))]
    return pairs_by_set, labels_by_set


def build_train_degree_matched_negative_mask(split_name, fold_index, degree_matched_negative_pairs):
    """(n_train_pairs,) bool, aligned with build_pairs_by_set's "train" pairs: True on its degree-matched negatives
    (the fit ones, then the validation ones), False on its positives and uniform negatives."""
    fold_pairs = load_fold_pairs(split_name, fold_index)
    fit_positive_pairs, fit_uniform_negative_pairs, validation_positive_pairs, validation_uniform_negative_pairs = \
        _split_off_validation_pairs(fold_pairs.train_positive_pairs, fold_pairs.train_uniform_negative_pairs,
                                    split_name, fold_index)
    _, fit_degree_matched_negative_pairs, _, validation_degree_matched_negative_pairs = _split_off_validation_pairs(
        fold_pairs.train_positive_pairs,
        degree_matched_negative_pairs[fold_pairs.positive_fold_indices[fold_index]["train"]], split_name, fold_index)
    return np.r_[np.zeros(len(fit_positive_pairs) + len(fit_uniform_negative_pairs), dtype=bool),
                 np.ones(len(fit_degree_matched_negative_pairs), dtype=bool),
                 np.zeros(len(validation_positive_pairs) + len(validation_uniform_negative_pairs), dtype=bool),
                 np.ones(len(validation_degree_matched_negative_pairs), dtype=bool)]


def load_scheme_test_negative_pairs(split_name, fold_index):
    """{test set name: (n_negatives, 2) node ids} of the test-negative scheme in ACIIDS_TEST_NEGATIVE_DIR, or None when
    the variable is unset (the split's own test negatives)."""
    test_negative_dir = os.environ.get(TEST_NEGATIVE_DIR_VARIABLE)
    if not test_negative_dir:
        return None
    with np.load(f"{test_negative_dir}/{split_name}_fold{fold_index + 1}.npz") as scheme_file:
        return {set_name: scheme_file[set_name] for set_name in config.TEST_SET_NAMES}


def build_graph_without_test_links(split_name, fold_index):
    """HeterogeneousGraph of every known link except the fold's test positives (no validation set: the old protocol's
    validation positives stay in), with the lncRNA PBPA / GIP and disease GIP similarities recomputed from it."""
    lncrna_disease_adjacency, lncrna_mirna_adjacency, mirna_disease_adjacency = load_association_matrices(split_name)
    test_positive_pairs = load_fold_pairs(split_name, fold_index).test_positive_pairs
    n_lncrnas = lncrna_disease_adjacency.shape[0]
    lncrna_disease_adjacency = lncrna_disease_adjacency.copy()
    lncrna_disease_adjacency[test_positive_pairs[:, 0], test_positive_pairs[:, 1] - n_lncrnas] = 0
    return _build_heterogeneous_graph(split_name, lncrna_disease_adjacency, lncrna_mirna_adjacency,
                                      mirna_disease_adjacency)


def build_full_graph(split_name):
    """HeterogeneousGraph of every known link of the split (the case study trains on it), with the lncRNA PBPA / GIP
    and disease GIP similarities computed from it."""
    return _build_heterogeneous_graph(split_name, *load_association_matrices(split_name))


def _build_heterogeneous_graph(split_name, lncrna_disease_adjacency, lncrna_mirna_adjacency, mirna_disease_adjacency):
    """HeterogeneousGraph of the given association matrices and the split's fixed similarities; the lncRNA PBPA / GIP
    and disease GIP similarities are computed from lncrna_disease_adjacency."""
    similarity_dir = f"{_split_dir(split_name)}/multi_similarities"
    disease_semantic_similarity = np.load(f"{similarity_dir}/di_semantic_similarity.npy")
    lncrna_gip_similarity, disease_gip_similarity = similarities.compute_lncrna_disease_gip_similarities(
        lncrna_disease_adjacency)
    return HeterogeneousGraph(
        lncrna_disease_adjacency=lncrna_disease_adjacency,
        lncrna_mirna_adjacency=lncrna_mirna_adjacency,
        mirna_disease_adjacency=mirna_disease_adjacency,
        lncrna_pbpa_similarity=similarities.compute_pbpa_similarity(disease_semantic_similarity,
                                                                    lncrna_disease_adjacency),
        lncrna_gip_similarity=lncrna_gip_similarity,
        disease_semantic_similarity=disease_semantic_similarity,
        disease_gip_similarity=disease_gip_similarity,
        mirna_functional_similarity=np.load(f"{similarity_dir}/mi_func_similarity.npy"),
        mirna_gip_similarity=np.load(f"{similarity_dir}/mi_gip_similarity.npy"))
