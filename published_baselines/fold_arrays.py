"""Plain-array inputs and outputs of the published baselines, one file per split and fold (numpy and scikit-learn only,
so the baselines' own environments can import it).

build_fold_arrays (project environment) writes cache/published_baselines/fold_inputs/<split>_fold<k>.npz:
  n_lncrnas, n_diseases                    ints
  lncrna_disease_adjacency                 (n_lncrnas, n_diseases) every known link of the split (completed labels)
  training_lncrna_disease_adjacency        the same without the fold's test positives (= its training positives)
  lncrna_mirna_adjacency, mirna_disease_adjacency, mirna_functional_similarity   fixed
  disease_semantic_similarity              (n_diseases, n_diseases) Disease-Ontology semantic similarity, diagonal 1
  training_lncrna_functional_similarity    (n_lncrnas, n_lncrnas) Chen et al. 2015 functional similarity (PBPA) of the
                                           training graph with the semantic similarity above, diagonal 1
  train_positive_pairs, train_uniform_negative_pairs, train_degree_matched_negative_pairs   node ids (n, 2), the
                                           split's training pairs (uniform 1:1, degree-matched 1:1 with the positives)
  <test set>_pairs, <test set>_labels      test_uniform, test_degree_matched, test_heuristic, test_mixed, built by
                                           dataset_files.build_pairs_by_set (the pairs our model is scored on)
Pairs hold node ids (disease node id = n_lncrnas + disease index), as every *_pairs array of the repository.
"""
import argparse
import json
import os

import numpy as np

REPOSITORY_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
# absolute: the drivers of the old repo's baselines run from ../ACIIDS2026. ACIIDS_FOLD_INPUT_DIR and
# ACIIDS_RESULT_CACHE_DIR move both elsewhere (negative_ratio_ablation/: one pair of folders per test-negative scheme);
# unset, they are the folders of the reported runs.
FOLD_INPUT_DIR = os.environ.get("ACIIDS_FOLD_INPUT_DIR", f"{REPOSITORY_ROOT}/cache/published_baselines/fold_inputs")
RESULT_CACHE_DIR = os.environ.get("ACIIDS_RESULT_CACHE_DIR", f"{REPOSITORY_ROOT}/cache/published_baselines")
TEST_SET_NAMES = ("test_uniform", "test_degree_matched", "test_heuristic", "test_mixed")
PAPER_LABEL_BY_TEST_SET = {"test_uniform": "U", "test_degree_matched": "D", "test_heuristic": "H", "test_mixed": "MIX"}
BASELINE_SPLITS = ("dataset1_v2026_leaf", "dataset2_v2026_leaf")
N_FOLDS = 5


def build_fold_input_path(split_name, fold_index):
    return f"{FOLD_INPUT_DIR}/{split_name}_fold{fold_index + 1}.npz"


def load_fold_arrays(split_name, fold_index):
    """dict of the arrays of build_fold_input_path (ints as Python ints)."""
    with np.load(build_fold_input_path(split_name, fold_index)) as fold_file:
        fold_arrays = {key: fold_file[key] for key in fold_file.files}
    for key in ("n_lncrnas", "n_diseases"):
        fold_arrays[key] = int(fold_arrays[key])
    return fold_arrays


def convert_pairs_to_indices(pairs, n_lncrnas):
    """(lncrna_indices, disease_indices) of node-id pairs (n, 2)."""
    return pairs[:, 0].astype(int), pairs[:, 1].astype(int) - n_lncrnas


def build_test_negative_cell_mask(fold_arrays):
    """(n_lncrnas, n_diseases) bool: the cells of every test negative of the fold (U, D, H and MIX), which a model that
    fits every unknown cell must leave out of its loss, as the original protocols leave out their test folds."""
    test_negative_cell_mask = np.zeros((fold_arrays["n_lncrnas"], fold_arrays["n_diseases"]), dtype=bool)
    for test_set_name in TEST_SET_NAMES:
        negative_pairs = fold_arrays[f"{test_set_name}_pairs"][fold_arrays[f"{test_set_name}_labels"] == 0]
        lncrna_indices, disease_indices = convert_pairs_to_indices(negative_pairs, fold_arrays["n_lncrnas"])
        test_negative_cell_mask[lncrna_indices, disease_indices] = True
    return test_negative_cell_mask


def compute_aupr(labels, scores):
    """Area under the precision-recall curve (trapezoidal, as the old repo's summaries)."""
    from sklearn.metrics import auc, precision_recall_curve
    precisions, recalls, _ = precision_recall_curve(labels, scores)
    return float(auc(recalls, precisions))


def build_result_path(method_name, split_name, seed_index, fold_index, extension):
    return f"{RESULT_CACHE_DIR}/{method_name}/{method_name}_{split_name}_seed{seed_index}_fold{fold_index + 1}.{extension}"


def save_fold_scores(method_name, split_name, seed_index, fold_index, scores_by_set, fold_arrays, run_details):
    """Save the test scores (npz: <test set>_scores, <test set>_labels) and their AUC / AUPR (json, with run_details);
    returns the json record."""
    from sklearn.metrics import roc_auc_score
    os.makedirs(f"{RESULT_CACHE_DIR}/{method_name}", exist_ok=True)
    fold_record = {"method": method_name, "split": split_name, "seed": seed_index, "fold": fold_index + 1,
                   **run_details}
    score_arrays = {}
    for test_set_name in TEST_SET_NAMES:
        labels = fold_arrays[f"{test_set_name}_labels"]
        scores = np.asarray(scores_by_set[test_set_name], dtype=np.float64)
        assert scores.shape == labels.shape and np.isfinite(scores).all(), test_set_name
        score_arrays[f"{test_set_name}_scores"], score_arrays[f"{test_set_name}_labels"] = scores, labels
        fold_record[f"auc_{test_set_name}"] = float(roc_auc_score(labels, scores))
        fold_record[f"aupr_{test_set_name}"] = compute_aupr(labels, scores)
    np.savez(build_result_path(method_name, split_name, seed_index, fold_index, "npz"), **score_arrays)
    with open(build_result_path(method_name, split_name, seed_index, fold_index, "json"), "w") as record_file:
        json.dump(fold_record, record_file, indent=1)
    print(f"{method_name} {split_name} seed{seed_index} fold{fold_index + 1}: " +
          " ".join(f"{PAPER_LABEL_BY_TEST_SET[test_set_name]} {fold_record[f'auc_{test_set_name}']:.4f}"
                   for test_set_name in TEST_SET_NAMES), flush=True)
    return fold_record


def is_fold_done(method_name, split_name, seed_index, fold_index):
    return os.path.exists(build_result_path(method_name, split_name, seed_index, fold_index, "json"))


def compute_gip_similarity(profiles):
    """(n_rows, n_rows) Gaussian interaction profile kernel, gamma = 1 / mean squared row norm, diagonal 1."""
    squared_norms = (profiles ** 2).sum(1)
    inverse_bandwidth = 1.0 / max(squared_norms.mean(), 1e-12)
    return np.exp(-inverse_bandwidth * np.maximum(squared_norms[:, None] + squared_norms[None, :]
                                                  - 2.0 * profiles @ profiles.T, 0.0))


def parse_run_arguments(default_seeds="0"):
    """(split_names, seed_indices, fold_indices) from the command line (folds 1-based on the command line)."""
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("splits", nargs="*", default=list(BASELINE_SPLITS))
    argument_parser.add_argument("--seeds", default=default_seeds)
    argument_parser.add_argument("--folds", default=",".join(str(k + 1) for k in range(N_FOLDS)))
    arguments = argument_parser.parse_args()
    return (arguments.splits, [int(seed) for seed in arguments.seeds.split(",")],
            [int(fold_number) - 1 for fold_number in arguments.folds.split(",")])
