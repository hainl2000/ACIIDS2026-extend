"""Random splits of the six v2026 datasets, made as the original random 5-fold split of the old repo's
data_preprocessing.ipynb (folds()), with the degree-matched and heuristic test negatives the old repo added to it.

    python build_random_splits.py                                  every split of RANDOM_SPLIT_SOURCES
    python build_random_splits.py dataset1_v2026_random ...        chosen splits
    python build_random_splits.py --write-index-digests <json>     content digests of every split's index/ files
    python build_random_splits.py --check-index-digests <json>     exit 1 when a split's index/ files differ from them
      (negative_ratio_ablation/random_split_index_digests.json holds those of the Mac build of 2026-12-31; a server
      that builds the splits itself checks against it, see compute_index_content_digests)

Each split <dataset>_v2026_random is written next to its leaf split <dataset>_v2026_leaf (data/our_dataset for Fu and
Zhou, data/paper_datasets for the four published datasets), from the leaf split's own files:
  labels       as recorded: the leaf split's lnc_di.csv without the labels its true-path completion added
               (index/implicit_added.npy, which only Fu has), so Fu keeps its 9250 labelled associations
  copied       basic/, interaction/lnc_mi.csv and mi_di.csv, provenance/, build_report.txt and the fold-independent
               similarities FOLD_INDEPENDENT_SIMILARITY_FILE_NAMES; the leaf split's per-fold similarity files are left
               out (they were computed on its folds, and nothing in this repository reads them)
  index/       the files of the old random split, read by dataset_files.py:
    positive_ij, negative_ij     every positive / unknown pair, row-major (node ids)
    positive5foldsidx            random.seed(BASE_SEED), the positive rows shuffled by random.shuffle and cut into
                                 N_RANDOM_SPLIT_FOLDS consecutive parts by sklearn KFold (no shuffle): a fold's test
                                 positives are one part, its training positives the other parts
    negative5foldsidx            the unknown pairs shuffled the same way after the positives; the first n_positives of
                                 them cut into folds as the positives (uniform negatives, 1:1; a fold's training
                                 negatives are the other folds' test negatives)
    negD_ij                      the degree-matched negatives dataset_files.load_degree_matched_negative_pairs draws for
                                 a split without this file (as for the old split), written out
    negH_fold<k>                 the heuristic test negatives of build_eval_splits.add_heuristic_negatives of the old
                                 repo: leaf_splits.draw_heuristic_negative_pairs on each fold's training graph, one
                                 generator seeded BASE_SEED + HEURISTIC_SEED_OFFSET for the five folds in turn
    split_report.json            per fold: counts, the test positives implied through the Disease Ontology by a training
                                 positive of the same lncRNA (the hierarchy leak the leaf split removes), the heuristic
                                 shares and the rule AUCs, as in the leaf splits' report; "split": "random"
               No val5foldsidx.npy, as in the old split: dataset_files holds out a random config.VALIDATION_RATE of the
               training pairs. No leaves.npy or implicit_added.npy: a random split has no leaves and no free pairs
               (test_negative_schemes.py reads a split without leaves.npy as one without free pairs).
A build on another machine can differ in negH_fold<k>: leaf_splits.draw_heuristic_negative_pairs takes the top
candidates in the order of np.argsort, whose order of tied scores depends on the CPU's sort routine (the Mac's arm64
build is the reference; an x86 server's build of 2027-01-01 differed). The other index files do not depend on it.
On Zhou the split is the old one: dataset2_v2026_random/index equals data/our_dataset/dataset2_v2026/index file by file
(and on Fu the old repo's our_dataset/dataset1_v2026/index), see compare_with_old_index.
"""
import argparse
import hashlib
import json
import os
import random
import shutil
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

import config
import dataset_files
import disease_ontology
import leaf_splits

N_RANDOM_SPLIT_FOLDS = 5
HEURISTIC_SEED_OFFSET = 3000            # the old repo's add_heuristic_negatives: np.random.default_rng(SEED + 3000)
RANDOM_SPLIT_SPLIT_LABEL = "random"
DATASET_DIRS = ("./data/our_dataset", "./data/paper_datasets")
RANDOM_SPLIT_SOURCES = {"dataset1_v2026_random": "dataset1_v2026_leaf",
                        "dataset2_v2026_random": "dataset2_v2026_leaf",
                        "lncrnadisease_benchmark_v2026_random": "lncrnadisease_benchmark_v2026_leaf",
                        "mndr_benchmark_v2026_random": "mndr_benchmark_v2026_leaf",
                        "hgcmlda_dataset1_v2026_random": "hgcmlda_dataset1_v2026_leaf",
                        "hgcmlda_dataset2_v2026_random": "hgcmlda_dataset2_v2026_leaf"}
# the old random splits of Fu and Zhou (data_preprocessing.ipynb), to check that the same procedure gives the same folds
OLD_RANDOM_SPLIT_INDEX_DIRS = {"dataset1_v2026_random": "../ACIIDS2026/our_dataset/dataset1_v2026/index",
                               "dataset2_v2026_random": "./data/our_dataset/dataset2_v2026/index"}
FOLD_INDEPENDENT_SIMILARITY_FILE_NAMES = ("di_semantic_similarity.npy", "mi_func_similarity.npy",
                                          "mi_gip_similarity.npy")
COPIED_ENTRY_NAMES = ("basic", "interaction", "provenance", "build_report.txt")


def deal_random_folds(n_positives, n_negatives):
    """(positive_fold_indices, negative_fold_indices), each a list of N_RANDOM_SPLIT_FOLDS {"train": rows, "test":
    rows} (rows of positive_ij / negative_ij, in shuffled order), exactly as folds() of data_preprocessing.ipynb."""
    random.seed(config.BASE_SEED)
    positive_rows, negative_rows = np.array(range(n_positives)), np.array(range(n_negatives))
    random.shuffle(positive_rows)
    random.shuffle(negative_rows)
    k_fold = KFold(n_splits=N_RANDOM_SPLIT_FOLDS)
    positive_fold_indices = [{"train": positive_rows[train_positions], "test": positive_rows[test_positions]}
                             for train_positions, test_positions in k_fold.split(positive_rows)]
    negative_fold_indices = [{"train": negative_rows[train_positions], "test": negative_rows[test_positions]}
                             for train_positions, test_positions in k_fold.split(negative_rows[:n_positives])]
    return positive_fold_indices, negative_fold_indices


def build_training_adjacency(labelled_adjacency, positive_pair_indices, train_rows):
    """(n_lncrnas, n_diseases) int 0/1: the fold's training positives."""
    training_adjacency = np.zeros_like(labelled_adjacency)
    training_adjacency[positive_pair_indices[train_rows, 0], positive_pair_indices[train_rows, 1]] = 1
    return training_adjacency


def draw_heuristic_negatives_by_fold(labelled_adjacency, positive_pair_indices, positive_fold_indices,
                                     lncrna_mirna_adjacency, mirna_disease_adjacency, disease_semantic_similarity):
    """Per fold, (n_test_positives, 3) int: lncRNA index, disease index, heuristic id, one hard negative per test
    positive in the order of the fold's test rows, as the old repo's add_heuristic_negatives draws them."""
    rng = np.random.default_rng(config.BASE_SEED + HEURISTIC_SEED_OFFSET)
    heuristic_negatives_by_fold = []
    for fold_rows in positive_fold_indices:
        training_adjacency = build_training_adjacency(labelled_adjacency, positive_pair_indices, fold_rows["train"])
        heuristic_negatives_by_fold.append(leaf_splits.draw_heuristic_negative_pairs(
            labelled_adjacency, training_adjacency, lncrna_mirna_adjacency, mirna_disease_adjacency,
            disease_semantic_similarity, positive_pair_indices[fold_rows["test"]], rng))
    return heuristic_negatives_by_fold


def compute_split_report(labelled_adjacency, disease_ancestor_matrix, lncrna_mirna_adjacency,
                                mirna_disease_adjacency, disease_semantic_similarity, positive_pair_indices,
                                negative_pair_indices, positive_fold_indices, negative_fold_indices,
                                degree_matched_negative_indices, heuristic_negatives_by_fold):
    """{"folds": [per-fold report]} after checking the folds: train and test positives partition the positives, and
    every test negative is an unknown pair. Pairs are indices (lncRNA index, disease index);
    degree_matched_negative_indices (n_positives, 2) is aligned with positive_pair_indices; disease_ancestor_matrix
    (n_diseases, n_diseases) has [j, k] = 1 when k is an ancestor of j."""
    n_lncrnas = labelled_adjacency.shape[0]
    mirna_path_counts = lncrna_mirna_adjacency @ mirna_disease_adjacency
    fold_reports = []
    for fold_index, fold_rows in enumerate(positive_fold_indices):
        train_rows, test_rows = fold_rows["train"], fold_rows["test"]
        assert len(np.intersect1d(train_rows, test_rows)) == 0 and len(train_rows) + len(test_rows) == \
            len(positive_pair_indices)
        training_adjacency = build_training_adjacency(labelled_adjacency, positive_pair_indices, train_rows)
        test_positive_indices = positive_pair_indices[test_rows]
        heuristic_negatives = heuristic_negatives_by_fold[fold_index]
        test_negative_indices_by_type = {
            "U": negative_pair_indices[negative_fold_indices[fold_index]["test"]],
            "D": degree_matched_negative_indices[test_rows],
            "H": heuristic_negatives[:, :2]}
        for test_negative_indices in test_negative_indices_by_type.values():
            assert len(test_negative_indices) == len(test_rows)
            assert labelled_adjacency[test_negative_indices[:, 0], test_negative_indices[:, 1]].sum() == 0, \
                "a negative is a known association"
        is_implied_by_training = ((training_adjacency @ disease_ancestor_matrix) > 0)[test_positive_indices[:, 0],
                                                                                       test_positive_indices[:, 1]]
        max_semantic_similarity = np.zeros(labelled_adjacency.shape)
        for lncrna_index in range(n_lncrnas):
            training_disease_indices = np.flatnonzero(training_adjacency[lncrna_index])
            if len(training_disease_indices):
                max_semantic_similarity[lncrna_index] = disease_semantic_similarity[:, training_disease_indices].max(1)
        log_lncrna_degrees, log_disease_degrees = np.log1p(training_adjacency.sum(1)), np.log1p(training_adjacency.sum(0))
        rule_score_maps = {"degree": log_lncrna_degrees[:, None] + log_disease_degrees[None, :],
                           "3-path": training_adjacency @ training_adjacency.T @ training_adjacency,
                           "miRNA-path": mirna_path_counts, "semantic": max_semantic_similarity}
        fold_report = {"fold": fold_index + 1, "test_pos": int(len(test_rows)), "train_pos": int(len(train_rows)),
                       "test_implied_by_training": int(is_implied_by_training.sum()), "free_share": 0.0,
                       "H_heuristic_share": {heuristic_name: float((heuristic_negatives[:, 2] == heuristic_id).mean())
                                             for heuristic_id, heuristic_name in enumerate(leaf_splits.HEURISTIC_NAMES)}}
        for test_set_label, test_negative_indices in test_negative_indices_by_type.items():
            test_pair_indices = np.vstack([test_positive_indices, test_negative_indices])
            test_labels = np.r_[np.ones(len(test_positive_indices)), np.zeros(len(test_negative_indices))]
            fold_report[f"rule_auc_{test_set_label}"] = {
                rule_name: float(leaf_splits.compute_rank_auc(test_labels, score_map[test_pair_indices[:, 0],
                                                                                    test_pair_indices[:, 1]]))
                for rule_name, score_map in rule_score_maps.items()}
        fold_reports.append(fold_report)
    return {"folds": fold_reports}


def find_dataset_dir(split_name):
    """The data folder (one of DATASET_DIRS) that holds split_name."""
    for dataset_dir in DATASET_DIRS:
        if os.path.isdir(f"{dataset_dir}/{split_name}"):
            return dataset_dir
    raise FileNotFoundError(f"{split_name} is in none of {DATASET_DIRS}")


def _remove_earlier_split(split_dir, split_label):
    """Delete split_dir only when it holds a split of the same kind (its report says "split": split_label)."""
    if not os.path.exists(split_dir):
        return
    report_path = f"{split_dir}/index/split_report.json"
    is_same_kind_of_split = False
    if os.path.exists(report_path):
        with open(report_path) as report_file:
            is_same_kind_of_split = json.load(report_file).get("split") == split_label
    assert is_same_kind_of_split, f"{split_dir} exists and is not a {split_label} split: not overwritten"
    shutil.rmtree(split_dir)


@dataclass
class LeafSplitInputs:
    """What a split built from a leaf split reads from it. lncrna_disease_frame: lnc_di.csv as the leaf split has it
    (Fu: with its true-path completion); labelled_adjacency (n_lncrnas, n_diseases) int 0/1: the labels as recorded
    (the completion's labels, index/implicit_added.npy, removed); lncrna_mirna_adjacency (n_lncrnas, n_mirnas),
    mirna_disease_adjacency (n_mirnas, n_diseases), disease_semantic_similarity (n_diseases, n_diseases),
    disease_ancestor_matrix (n_diseases, n_diseases); source_name: the "source" of the leaf split's report."""
    lncrna_disease_frame: pd.DataFrame
    labelled_adjacency: np.ndarray
    has_implicit_positives: bool
    lncrna_mirna_adjacency: np.ndarray
    mirna_disease_adjacency: np.ndarray
    disease_semantic_similarity: np.ndarray
    disease_ancestor_matrix: np.ndarray
    source_name: str


def load_leaf_split_inputs(leaf_split_dir, disease_ontology_graph):
    """LeafSplitInputs of the leaf split in leaf_split_dir."""
    lncrna_disease_frame = pd.read_csv(f"{leaf_split_dir}/interaction/lnc_di.csv", index_col="0")
    n_lncrnas = lncrna_disease_frame.shape[0]
    implicit_positive_pairs = np.load(f"{leaf_split_dir}/index/implicit_added.npy")
    labelled_adjacency = lncrna_disease_frame.to_numpy().astype(int)
    if len(implicit_positive_pairs):
        labelled_adjacency[implicit_positive_pairs[:, 0], implicit_positive_pairs[:, 1] - n_lncrnas] = 0
    with open(f"{leaf_split_dir}/index/split_report.json") as report_file:
        source_name = json.load(report_file)["source"]
    return LeafSplitInputs(
        lncrna_disease_frame=lncrna_disease_frame, labelled_adjacency=labelled_adjacency,
        has_implicit_positives=len(implicit_positive_pairs) > 0,
        lncrna_mirna_adjacency=pd.read_csv(f"{leaf_split_dir}/interaction/lnc_mi.csv", index_col="0").to_numpy(float),
        mirna_disease_adjacency=pd.read_csv(f"{leaf_split_dir}/interaction/mi_di.csv", index_col="0").to_numpy(float),
        disease_semantic_similarity=np.load(f"{leaf_split_dir}/multi_similarities/di_semantic_similarity.npy"),
        disease_ancestor_matrix=build_disease_ancestor_matrix_of_split(
            leaf_split_dir, list(lncrna_disease_frame.columns), disease_ontology_graph),
        source_name=source_name)


def build_disease_ancestor_matrix_of_split(split_dir, disease_names, disease_ontology_graph):
    """(n_diseases, n_diseases) ancestor matrix of a split, as test_negative_schemes.py builds it: from the DOIDs of
    basic/disease.csv for a published dataset (its lnc_di.csv columns are MeSH names), else from the column names."""
    with open(f"{split_dir}/basic/disease.csv") as disease_file:
        has_disease_doid_table = disease_file.readline().strip().startswith("name,doid")
    if has_disease_doid_table:
        disease_table = pd.read_csv(f"{split_dir}/basic/disease.csv")
        disease_doids = [disease_doid if isinstance(disease_doid, str) else None for disease_doid in disease_table["doid"]]
        return leaf_splits.build_disease_ancestor_matrix_from_doids(disease_doids, disease_ontology_graph)
    return disease_ontology.build_disease_ancestor_matrix(disease_names, disease_ontology_graph)


def write_split_folder(leaf_split_dir, split_dir, leaf_split_inputs, split_label):
    """basic/, interaction/ (lnc_di.csv with the labels as recorded), provenance/, build_report.txt and the
    fold-independent similarities of split_dir, from the leaf split; an empty index/. An earlier split_dir is replaced
    only when it is a split_label split."""
    _remove_earlier_split(split_dir, split_label)
    os.makedirs(f"{split_dir}/multi_similarities")
    os.makedirs(f"{split_dir}/index")
    for entry_name in COPIED_ENTRY_NAMES:
        source_path = f"{leaf_split_dir}/{entry_name}"
        if os.path.isdir(source_path):
            shutil.copytree(source_path, f"{split_dir}/{entry_name}")
        elif os.path.exists(source_path):
            shutil.copy2(source_path, f"{split_dir}/{entry_name}")
    if leaf_split_inputs.has_implicit_positives:
        lncrna_disease_frame = leaf_split_inputs.lncrna_disease_frame
        pd.DataFrame(leaf_split_inputs.labelled_adjacency, index=lncrna_disease_frame.index,
                     columns=lncrna_disease_frame.columns).to_csv(f"{split_dir}/interaction/lnc_di.csv")
    for file_name in FOLD_INDEPENDENT_SIMILARITY_FILE_NAMES:
        shutil.copy2(f"{leaf_split_dir}/multi_similarities/{file_name}", f"{split_dir}/multi_similarities/{file_name}")


def compare_with_old_index(old_index_dir, split_dir):
    """{file name: True when equal} for the .npy files of old_index_dir against split_dir/index, or {} when
    old_index_dir is None or absent (a fold file is compared entry by entry: same keys, equal arrays or both None)."""
    if old_index_dir is None or not os.path.isdir(old_index_dir):
        return {}
    is_equal_by_file = {}
    for file_name in sorted(name for name in os.listdir(old_index_dir) if name.endswith(".npy")):
        old_array = np.load(f"{old_index_dir}/{file_name}", allow_pickle=True)
        new_array = np.load(f"{split_dir}/index/{file_name}", allow_pickle=True)
        if old_array.dtype == object:
            is_equal_by_file[file_name] = len(old_array) == len(new_array) and all(
                old_entry.keys() == new_entry.keys() and
                all((old_entry[key] is None and new_entry[key] is None) or
                    (old_entry[key] is not None and new_entry[key] is not None and
                     np.array_equal(old_entry[key], new_entry[key])) for key in old_entry)
                for old_entry, new_entry in zip(old_array, new_array))
        else:
            is_equal_by_file[file_name] = np.array_equal(old_array, new_array)
    return is_equal_by_file


def describe_old_index_check(is_equal_by_file, old_split_label):
    """" | old <label> split: <file> equal|DIFFERENT ..." for a summary line, or "" when nothing was compared."""
    if not is_equal_by_file:
        return ""
    return f" | old {old_split_label} split: " + " ".join(f"{file_name} {'equal' if is_equal else 'DIFFERENT'}"
                                                         for file_name, is_equal in is_equal_by_file.items())


def compute_index_content_digests(split_dir):
    """{index file name: sha1 hex digest of its values} of a split's .npy index files. An integer array is hashed
    by its shape and its values as int64; a fold file (an array of dicts: {"train": rows, "test": rows}, or the
    validation groups {"pos_pairs": pairs, "lnc": lncRNA indices or None}) by its entries in key order, fold after
    fold, so the digest does not depend on the numpy version that pickled the file. The digest of a fold file of
    {"train", "test"} entries is that of the 2026-12-31 version of this function."""
    index_dir = f"{split_dir}/index"
    digest_by_file_name = {}
    for file_name in sorted(name for name in os.listdir(index_dir) if name.endswith(".npy")):
        index_values = np.load(f"{index_dir}/{file_name}", allow_pickle=True)
        content_hash = hashlib.sha1()
        if index_values.dtype == object:
            for fold_entry in index_values:
                is_train_test_entry = set(fold_entry) == {"train", "test"}
                for key in (("train", "test") if is_train_test_entry else sorted(fold_entry)):
                    if not is_train_test_entry:
                        content_hash.update(key.encode())
                    if fold_entry[key] is None:
                        content_hash.update(b"None")
                        continue
                    entry_values = np.asarray(fold_entry[key])
                    assert np.issubdtype(entry_values.dtype, np.integer), f"{file_name}: {key} {entry_values.dtype}"
                    if not is_train_test_entry:
                        content_hash.update(str(entry_values.shape).encode())
                    content_hash.update(np.ascontiguousarray(entry_values, dtype=np.int64).tobytes())
        else:
            assert np.issubdtype(index_values.dtype, np.integer), f"{file_name}: {index_values.dtype}"
            content_hash.update(str(index_values.shape).encode())
            content_hash.update(np.ascontiguousarray(index_values, dtype=np.int64).tobytes())
        digest_by_file_name[file_name] = content_hash.hexdigest()
    return digest_by_file_name


def find_split_dir_from_source(split_name, source_split_name):
    """data/<our_dataset | paper_datasets>/<split_name>: next to its source (leaf) split."""
    return f"{find_dataset_dir(source_split_name)}/{split_name}"


def write_index_digests(digest_path, split_dirs_by_name):
    """Write {split name: compute_index_content_digests} of every split of split_dirs_by_name to digest_path."""
    digest_by_file_by_split = {split_name: compute_index_content_digests(split_dir)
                               for split_name, split_dir in split_dirs_by_name.items()}
    with open(digest_path, "w") as digest_file:
        json.dump(digest_by_file_by_split, digest_file, indent=1, sort_keys=True)
        digest_file.write("\n")
    print(f"index digests of {len(digest_by_file_by_split)} splits -> {digest_path}", flush=True)


def check_index_digests(digest_path, split_dirs_by_name):
    """Exit code: 0 when the index/ of every split of digest_path (found in split_dirs_by_name) has its content
    digests, else 1 (the differing or missing files are printed)."""
    with open(digest_path) as digest_file:
        expected_digest_by_file_by_split = json.load(digest_file)
    differing_file_paths = []
    for split_name, expected_digest_by_file in expected_digest_by_file_by_split.items():
        digest_by_file_name = compute_index_content_digests(split_dirs_by_name[split_name])
        differing_file_paths += [f"{split_name}/index/{file_name}"
                                 for file_name in sorted(set(expected_digest_by_file) | set(digest_by_file_name))
                                 if digest_by_file_name.get(file_name) != expected_digest_by_file.get(file_name)]
    if differing_file_paths:
        print(f"DIFFERENT from {digest_path}: {', '.join(differing_file_paths)}", flush=True)
        return 1
    print(f"the index files of {len(expected_digest_by_file_by_split)} splits equal {digest_path}", flush=True)
    return 0


def find_random_split_dirs_by_name():
    """{random split name: its folder} for every split of RANDOM_SPLIT_SOURCES."""
    return {random_split_name: find_split_dir_from_source(random_split_name, leaf_split_name)
            for random_split_name, leaf_split_name in RANDOM_SPLIT_SOURCES.items()}


def run_random_split(random_split_name, disease_ontology_graph):
    """Write data/<...>/<random_split_name>/ from its leaf split; returns one summary line."""
    leaf_split_name = RANDOM_SPLIT_SOURCES[random_split_name]
    dataset_dir = find_dataset_dir(leaf_split_name)
    leaf_split_dir, random_split_dir = f"{dataset_dir}/{leaf_split_name}", f"{dataset_dir}/{random_split_name}"
    leaf_split_inputs = load_leaf_split_inputs(leaf_split_dir, disease_ontology_graph)
    labelled_adjacency = leaf_split_inputs.labelled_adjacency
    n_lncrnas = labelled_adjacency.shape[0]

    def convert_to_node_ids(pair_indices):
        return np.column_stack([pair_indices[:, 0], pair_indices[:, 1] + n_lncrnas])

    positive_pair_indices = np.argwhere(labelled_adjacency == 1)
    negative_pair_indices = np.argwhere(labelled_adjacency == 0)
    positive_fold_indices, negative_fold_indices = deal_random_folds(len(positive_pair_indices),
                                                                     len(negative_pair_indices))
    write_split_folder(leaf_split_dir, random_split_dir, leaf_split_inputs, RANDOM_SPLIT_SPLIT_LABEL)
    index_dir = f"{random_split_dir}/index"
    np.save(f"{index_dir}/positive_ij.npy", convert_to_node_ids(positive_pair_indices))
    np.save(f"{index_dir}/negative_ij.npy", convert_to_node_ids(negative_pair_indices))
    np.save(f"{index_dir}/positive5foldsidx.npy", np.array(positive_fold_indices), allow_pickle=True)
    np.save(f"{index_dir}/negative5foldsidx.npy", np.array(negative_fold_indices), allow_pickle=True)
    config.DATASET_DIR = dataset_dir         # dataset_files reads the split from config.DATASET_DIR
    degree_matched_negative_pairs = dataset_files.load_degree_matched_negative_pairs(random_split_name)
    np.save(f"{index_dir}/negD_ij.npy", degree_matched_negative_pairs)
    degree_matched_negative_indices = np.column_stack([degree_matched_negative_pairs[:, 0],
                                                       degree_matched_negative_pairs[:, 1] - n_lncrnas])
    heuristic_negatives_by_fold = draw_heuristic_negatives_by_fold(
        labelled_adjacency, positive_pair_indices, positive_fold_indices, leaf_split_inputs.lncrna_mirna_adjacency,
        leaf_split_inputs.mirna_disease_adjacency, leaf_split_inputs.disease_semantic_similarity)
    for fold_index, heuristic_negatives in enumerate(heuristic_negatives_by_fold):
        np.save(f"{index_dir}/negH_fold{fold_index + 1}.npy",
                np.column_stack([convert_to_node_ids(heuristic_negatives[:, :2]), heuristic_negatives[:, 2]]))
    split_report = {"source": leaf_split_inputs.source_name, "split": RANDOM_SPLIT_SPLIT_LABEL, **compute_split_report(
        labelled_adjacency, leaf_split_inputs.disease_ancestor_matrix, leaf_split_inputs.lncrna_mirna_adjacency,
        leaf_split_inputs.mirna_disease_adjacency, leaf_split_inputs.disease_semantic_similarity,
        positive_pair_indices, negative_pair_indices, positive_fold_indices, negative_fold_indices,
        degree_matched_negative_indices, heuristic_negatives_by_fold)}
    with open(f"{index_dir}/split_report.json", "w") as report_file:
        json.dump(split_report, report_file, indent=1)

    fold_reports = split_report["folds"]
    n_test_positives = sum(fold_report["test_pos"] for fold_report in fold_reports)
    n_implied_test_positives = sum(fold_report["test_implied_by_training"] for fold_report in fold_reports)
    degree_rule_aucs = {test_set_label: np.mean([fold_report[f"rule_auc_{test_set_label}"]["degree"]
                                                 for fold_report in fold_reports]) for test_set_label in "UDH"}
    old_split_check = describe_old_index_check(
        compare_with_old_index(OLD_RANDOM_SPLIT_INDEX_DIRS.get(random_split_name), random_split_dir), "random")
    return (f"{random_split_name}: {int(labelled_adjacency.sum())} positives, test positives per fold "
            f"{[fold_report['test_pos'] for fold_report in fold_reports]}, "
            f"{100 * n_implied_test_positives / n_test_positives:.1f}% of test positives implied by a training positive, "
            f"degree-rule AUC U {degree_rule_aucs['U']:.3f} D {degree_rule_aucs['D']:.3f} H {degree_rule_aucs['H']:.3f}"
            f" -> {random_split_dir}{old_split_check}")


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("split_names", nargs="*", help=f"splits to build (default: all of {list(RANDOM_SPLIT_SOURCES)})")
    digest_options = parser.add_mutually_exclusive_group()
    digest_options.add_argument("--write-index-digests", metavar="JSON",
                                help="write the content digests of every split's index/ files, build nothing")
    digest_options.add_argument("--check-index-digests", metavar="JSON",
                                help="compare every split's index/ files with these digests, build nothing")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_arguments()
    digest_path = arguments.write_index_digests or arguments.check_index_digests
    digest_path = os.path.abspath(digest_path) if digest_path else None     # given from the caller's folder
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    if arguments.write_index_digests:
        write_index_digests(digest_path, find_random_split_dirs_by_name())
        sys.exit(0)
    if arguments.check_index_digests:
        sys.exit(check_index_digests(digest_path, find_random_split_dirs_by_name()))
    chosen_split_names = arguments.split_names or list(RANDOM_SPLIT_SOURCES)
    assert all(split_name in RANDOM_SPLIT_SOURCES for split_name in chosen_split_names), list(RANDOM_SPLIT_SOURCES)
    ontology_graph = disease_ontology.load_disease_ontology_graph()
    for split_name in chosen_split_names:
        print(run_random_split(split_name, ontology_graph), flush=True)
