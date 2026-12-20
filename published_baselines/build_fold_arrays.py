"""Write the plain-array fold inputs of the published baselines (format: fold_arrays.py), in the project environment.

    python published_baselines/build_fold_arrays.py                       both leaf splits of fold_arrays.BASELINE_SPLITS
    python published_baselines/build_fold_arrays.py dataset2_v2026_leaf   chosen splits

The test pairs are those of dataset_files.build_pairs_by_set, the pairs our model is scored on (MIX drawn with the same
seed). The training graph is dataset_files.build_graph_without_test_links: no validation set, every training positive.
"""
import os
import sys

REPOSITORY_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, REPOSITORY_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPOSITORY_ROOT)

import numpy as np

import dataset_files
import fold_arrays
import similarities


def build_split_fold_arrays(split_name):
    degree_matched_negative_pairs = dataset_files.load_degree_matched_negative_pairs(split_name)
    lncrna_disease_adjacency = dataset_files.load_association_matrices(split_name)[0]
    n_lncrnas, n_diseases = lncrna_disease_adjacency.shape
    os.makedirs(fold_arrays.FOLD_INPUT_DIR, exist_ok=True)
    for fold_index in range(dataset_files.load_n_folds(split_name)):
        fold_pairs = dataset_files.load_fold_pairs(split_name, fold_index)
        pairs_by_set, labels_by_set = dataset_files.build_pairs_by_set(split_name, fold_index,
                                                                       degree_matched_negative_pairs)
        training_graph = dataset_files.build_graph_without_test_links(split_name, fold_index)
        training_adjacency = training_graph.lncrna_disease_adjacency
        assert training_adjacency.sum() == len(fold_pairs.train_positive_pairs)
        disease_semantic_similarity = training_graph.disease_semantic_similarity.copy()
        np.fill_diagonal(disease_semantic_similarity, 1.0)
        training_lncrna_functional_similarity = similarities.compute_vectorized_pbpa_similarity(
            disease_semantic_similarity, training_adjacency)
        np.fill_diagonal(training_lncrna_functional_similarity, 1.0)
        train_rows = fold_pairs.positive_fold_indices[fold_index]["train"]
        arrays = {"n_lncrnas": np.array(n_lncrnas), "n_diseases": np.array(n_diseases),
                  "lncrna_disease_adjacency": lncrna_disease_adjacency,
                  "training_lncrna_disease_adjacency": training_adjacency,
                  "lncrna_mirna_adjacency": training_graph.lncrna_mirna_adjacency,
                  "mirna_disease_adjacency": training_graph.mirna_disease_adjacency,
                  "mirna_functional_similarity": training_graph.mirna_functional_similarity,
                  "disease_semantic_similarity": disease_semantic_similarity,
                  "training_lncrna_functional_similarity": training_lncrna_functional_similarity,
                  "train_positive_pairs": fold_pairs.train_positive_pairs,
                  "train_uniform_negative_pairs": fold_pairs.train_uniform_negative_pairs,
                  "train_degree_matched_negative_pairs": degree_matched_negative_pairs[train_rows]}
        for test_set_name in fold_arrays.TEST_SET_NAMES:
            arrays[f"{test_set_name}_pairs"] = pairs_by_set[test_set_name]
            arrays[f"{test_set_name}_labels"] = labels_by_set[test_set_name]
        np.savez(fold_arrays.build_fold_input_path(split_name, fold_index), **arrays)
        print(f"{split_name} fold{fold_index + 1}: train {len(fold_pairs.train_positive_pairs)} positives + "
              f"{len(fold_pairs.train_uniform_negative_pairs)} uniform negatives; " +
              " ".join(f"{fold_arrays.PAPER_LABEL_BY_TEST_SET[name]} {len(pairs_by_set[name])}"
                       for name in fold_arrays.TEST_SET_NAMES), flush=True)


if __name__ == "__main__":
    for split_name in [argument for argument in sys.argv[1:] if not argument.startswith("--")] or \
            fold_arrays.BASELINE_SPLITS:
        build_split_fold_arrays(split_name)
