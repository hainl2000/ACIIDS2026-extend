"""Cold-start lncRNA splits of the six v2026 datasets, made as the old repo's build_eval_splits.py built
dataset1_v2026_cs and dataset2_v2026_cs (split "cold-start lncRNA"): every association of a test lncRNA is a test pair,
so a test lncRNA has no link in the training graph.

    python build_cold_start_splits.py                                  every split of COLD_START_SPLIT_SOURCES
    python build_cold_start_splits.py dataset1_v2026_cs ...            chosen splits
    python build_cold_start_splits.py --write-index-digests <json>     content digests of every split's index/ files
    python build_cold_start_splits.py --check-index-digests <json>     exit 1 when a split's index/ files differ from them
      (negative_ratio_ablation/cold_start_split_index_digests.json holds those of the Mac build of 2027-01-01; a server
      that builds the splits itself checks against it)

Each split <dataset>_v2026_cs is written next to its leaf split <dataset>_v2026_leaf (data/our_dataset for Fu and
Zhou, data/paper_datasets for the four published datasets) from the leaf split's own files, as build_random_splits.py
writes a random split: the labels as recorded (Fu keeps its 9250 labelled associations, without the true-path
completion), and the same copied files. index/ comes from one generator seeded BASE_SEED, drawn in this order (the
order of build_eval_splits.build):
  positive_ij, negative_ij   every positive / unknown pair, row-major (node ids)
  positive5foldsidx          the positives grouped by lncRNA; the groups dealt largest first (ties in a random order),
                             each into one of the folds with the fewest positives so far (chosen at random): a fold's
                             test positives are every positive of its lncRNAs, its training positives the others
  negative5foldsidx          per fold, uniform negatives drawn without replacement: first as many training negatives as
                             training positives among the unknown pairs of the other folds' lncRNAs, then as many test
                             negatives as test positives among those of the fold's lncRNAs (a lncRNA without any
                             association is in no fold, and none of its pairs is drawn)
  negD_ij                    one degree-matched negative per positive, aligned with positive_ij: the same lncRNA and a
                             disease drawn with probability proportional to its degree among the diseases not yet used
                             for the lncRNA (the fallbacks of dataset_files.load_degree_matched_negative_pairs)
  val5foldsidx               per fold, whole training lncRNAs holding about VALIDATION_POSITIVE_RATE of the training
                             positives (own generator BASE_SEED + VALIDATION_SEED_OFFSET + fold, so the draws above are
                             unchanged): {"pos_pairs": their positives (node ids), "lnc": their indices}; dataset_files
                             holds out every training negative of these lncRNAs with them
  negH_fold<k>               the heuristic test negatives of leaf_splits.draw_heuristic_negative_pairs on each fold's
                             training graph, the generator above continued fold after fold
  split_report.json          as build_random_splits.py writes it, "split": "cold-start lncRNA"
No leaves.npy: test_negative_schemes.py reads the split as one without free pairs. As for build_random_splits.py,
a build on another machine can differ in negH_fold<k> (np.argsort's order of tied heuristic scores); the Mac's build is
the reference. On Fu and Zhou index/ equals the old
repo's our_dataset/dataset{1,2}_v2026_cs/index file by file (build_random_splits.compare_with_old_index), as did the
data/our_dataset/dataset{1,2}_v2026_cs folders this script replaces (built by the old repo on 2026-12-15).
"""
import argparse
import json
import os
import sys

import numpy as np

import build_random_splits
import config
import disease_ontology
import leaf_splits

N_COLD_START_SPLIT_FOLDS = 5
VALIDATION_POSITIVE_RATE = 0.1       # build_eval_splits.VAL_RATIO
VALIDATION_SEED_OFFSET = 1000        # build_eval_splits: np.random.default_rng(SEED + 1000 + fold)
COLD_START_SPLIT_LABEL = "cold-start lncRNA"
COLD_START_SPLIT_SOURCES = {"dataset1_v2026_cs": "dataset1_v2026_leaf",
                            "dataset2_v2026_cs": "dataset2_v2026_leaf",
                            "lncrnadisease_benchmark_v2026_cs": "lncrnadisease_benchmark_v2026_leaf",
                            "mndr_benchmark_v2026_cs": "mndr_benchmark_v2026_leaf",
                            "hgcmlda_dataset1_v2026_cs": "hgcmlda_dataset1_v2026_leaf",
                            "hgcmlda_dataset2_v2026_cs": "hgcmlda_dataset2_v2026_leaf"}
# the cold-start splits of Fu and Zhou the old repo built (build_eval_splits.py), to check that this port gives them
OLD_COLD_START_SPLIT_INDEX_DIRS = {"dataset1_v2026_cs": "../ACIIDS2026/our_dataset/dataset1_v2026_cs/index",
                                   "dataset2_v2026_cs": "../ACIIDS2026/our_dataset/dataset2_v2026_cs/index"}


def group_positives_by_lncrna(positive_pair_indices):
    """[[rows of positive_pair_indices of one lncRNA], ...], the lncRNAs in the order they first appear among the
    positives (row-major), as build_eval_splits.groups_for."""
    positive_rows_by_lncrna = {}
    for positive_row, lncrna_index in enumerate(positive_pair_indices[:, 0]):
        positive_rows_by_lncrna.setdefault(int(lncrna_index), []).append(positive_row)
    return list(positive_rows_by_lncrna.values())


def deal_groups_into_folds(lncrna_groups, rng):
    """[test rows of each fold, sorted]: the groups by decreasing size (ties in the order of one uniform number per
    group, drawn in group order), each into one of the folds with the fewest positives so far, chosen at random (as
    build_eval_splits.assign_folds)."""
    tie_break_uniforms = [rng.random() for _ in lncrna_groups]
    group_order = sorted(range(len(lncrna_groups)),
                         key=lambda group_index: (-len(lncrna_groups[group_index]), tie_break_uniforms[group_index]))
    fold_sizes = np.zeros(N_COLD_START_SPLIT_FOLDS)
    fold_index_by_group = {}
    for group_index in group_order:
        smallest_fold_mask = fold_sizes == fold_sizes.min()
        fold_index = int(np.flatnonzero(smallest_fold_mask)[rng.integers(smallest_fold_mask.sum())])
        fold_index_by_group[group_index] = fold_index
        fold_sizes[fold_index] += len(lncrna_groups[group_index])
    test_rows_by_fold = [[] for _ in range(N_COLD_START_SPLIT_FOLDS)]
    for group_index, fold_index in fold_index_by_group.items():
        test_rows_by_fold[fold_index] += lncrna_groups[group_index]
    return [np.array(sorted(test_rows)) for test_rows in test_rows_by_fold]


def draw_uniform_negative_folds(negative_pair_indices, positive_pair_indices, test_rows_by_fold, rng):
    """[{"train": rows, "test": rows} of negative_pair_indices per fold]: the training negatives among the pairs of the
    other folds' lncRNAs, then the test negatives among the pairs of the fold's lncRNAs, each without replacement and as
    many as the fold's training / test positives (as build_eval_splits.uniform_negatives with cold_start)."""
    fold_index_by_lncrna = {}
    for fold_index, test_rows in enumerate(test_rows_by_fold):
        for positive_row in test_rows:
            fold_index_by_lncrna[int(positive_pair_indices[positive_row, 0])] = fold_index
    negative_fold_indices = np.array([fold_index_by_lncrna.get(int(lncrna_index), -1)
                                      for lncrna_index in negative_pair_indices[:, 0]])
    negative_folds = []
    for fold_index, test_rows in enumerate(test_rows_by_fold):
        n_train_negatives = sum(len(other_test_rows) for other_fold_index, other_test_rows in enumerate(test_rows_by_fold)
                                if other_fold_index != fold_index)
        train_negative_pool = np.flatnonzero((negative_fold_indices != fold_index) & (negative_fold_indices >= 0))
        test_negative_pool = np.flatnonzero(negative_fold_indices == fold_index)
        train_negative_rows = rng.choice(train_negative_pool, n_train_negatives, replace=False)
        test_negative_rows = rng.choice(test_negative_pool, len(test_rows), replace=False)
        negative_folds.append({"train": train_negative_rows, "test": test_negative_rows})
    return negative_folds


def draw_degree_matched_negative_indices(labelled_adjacency, positive_pair_indices, rng):
    """(n_positives, 2) indices, one per positive: its lncRNA and a disease drawn with probability proportional to its
    degree among the diseases not yet used for the lncRNA (linked or drawn), else uniformly among them, else among the
    unlinked diseases by degree, else uniformly (as build_eval_splits.degree_negatives)."""
    disease_degrees = labelled_adjacency.sum(0)
    used_pair_mask, unlinked_pair_mask = labelled_adjacency > 0, labelled_adjacency == 0
    degree_matched_negative_indices = np.empty_like(positive_pair_indices)
    for positive_row, (lncrna_index, _) in enumerate(positive_pair_indices):
        for disease_weights in (disease_degrees * ~used_pair_mask[lncrna_index],
                                (~used_pair_mask[lncrna_index]).astype(float),
                                disease_degrees * unlinked_pair_mask[lncrna_index],
                                unlinked_pair_mask[lncrna_index].astype(float)):
            if disease_weights.sum() > 0:
                break
        disease_index = rng.choice(labelled_adjacency.shape[1], p=disease_weights / disease_weights.sum())
        used_pair_mask[lncrna_index, disease_index] = True
        degree_matched_negative_indices[positive_row] = (lncrna_index, disease_index)
    return degree_matched_negative_indices


def choose_validation_groups(lncrna_groups, positive_pair_indices, test_rows_by_fold):
    """[{"pos_pairs": (n, 2) indices, "lnc": lncRNA indices} per fold]: whole training lncRNAs, in the order of a
    permutation of the fold's training groups (generator BASE_SEED + VALIDATION_SEED_OFFSET + fold), until their
    positives reach VALIDATION_POSITIVE_RATE of the fold's training positives (as build_eval_splits.build)."""
    validation_groups_by_fold = []
    for fold_index, test_rows in enumerate(test_rows_by_fold):
        validation_rng = np.random.default_rng(config.BASE_SEED + VALIDATION_SEED_OFFSET + fold_index)
        test_row_set = set(test_rows.tolist())
        candidate_groups = [group for group in lncrna_groups if group[0] not in test_row_set]
        target_count = VALIDATION_POSITIVE_RATE * (len(positive_pair_indices) - len(test_row_set))
        chosen_rows, n_chosen_positives = [], 0
        for candidate_index in validation_rng.permutation(len(candidate_groups)):
            if n_chosen_positives >= target_count:
                break
            chosen_rows += candidate_groups[candidate_index]
            n_chosen_positives += len(candidate_groups[candidate_index])
        chosen_rows = np.array(sorted(chosen_rows))
        validation_groups_by_fold.append({"pos_pairs": positive_pair_indices[chosen_rows],
                                          "lnc": np.unique(positive_pair_indices[chosen_rows, 0])})
    return validation_groups_by_fold


def find_cold_start_split_dirs_by_name():
    """{cold-start split name: its folder} for every split of COLD_START_SPLIT_SOURCES."""
    return {split_name: build_random_splits.find_split_dir_from_source(split_name, leaf_split_name)
            for split_name, leaf_split_name in COLD_START_SPLIT_SOURCES.items()}


def run_cold_start_split(cold_start_split_name, disease_ontology_graph):
    """Write data/<...>/<cold_start_split_name>/ from its leaf split; returns one summary line."""
    leaf_split_name = COLD_START_SPLIT_SOURCES[cold_start_split_name]
    dataset_dir = build_random_splits.find_dataset_dir(leaf_split_name)
    leaf_split_dir, cold_start_split_dir = f"{dataset_dir}/{leaf_split_name}", f"{dataset_dir}/{cold_start_split_name}"
    leaf_split_inputs = build_random_splits.load_leaf_split_inputs(leaf_split_dir, disease_ontology_graph)
    labelled_adjacency = leaf_split_inputs.labelled_adjacency
    n_lncrnas = labelled_adjacency.shape[0]

    def convert_to_node_ids(pair_indices):
        return np.column_stack([pair_indices[:, 0], pair_indices[:, 1] + n_lncrnas])

    rng = np.random.default_rng(config.BASE_SEED)
    positive_pair_indices = np.argwhere(labelled_adjacency == 1)
    negative_pair_indices = np.argwhere(labelled_adjacency == 0)
    lncrna_groups = group_positives_by_lncrna(positive_pair_indices)
    test_rows_by_fold = deal_groups_into_folds(lncrna_groups, rng)
    negative_fold_indices = draw_uniform_negative_folds(negative_pair_indices, positive_pair_indices,
                                                        test_rows_by_fold, rng)
    degree_matched_negative_indices = draw_degree_matched_negative_indices(labelled_adjacency, positive_pair_indices,
                                                                           rng)
    all_positive_rows = np.arange(len(positive_pair_indices))
    positive_fold_indices = [{"train": np.setdiff1d(all_positive_rows, test_rows), "test": test_rows}
                             for test_rows in test_rows_by_fold]
    validation_groups_by_fold = choose_validation_groups(lncrna_groups, positive_pair_indices, test_rows_by_fold)
    heuristic_negatives_by_fold = []
    for fold_rows, fold_negative_rows in zip(positive_fold_indices, negative_fold_indices):
        training_adjacency = build_random_splits.build_training_adjacency(labelled_adjacency, positive_pair_indices,
                                                                          fold_rows["train"])
        heuristic_negatives_by_fold.append(leaf_splits.draw_heuristic_negative_pairs(
            labelled_adjacency, training_adjacency, leaf_split_inputs.lncrna_mirna_adjacency,
            leaf_split_inputs.mirna_disease_adjacency, leaf_split_inputs.disease_semantic_similarity,
            positive_pair_indices[fold_rows["test"]], rng))
        test_lncrna_indices = set(positive_pair_indices[fold_rows["test"], 0].tolist())
        assert not test_lncrna_indices & set(positive_pair_indices[fold_rows["train"], 0].tolist()), \
            "a test lncRNA has training positives"
        assert not test_lncrna_indices & set(negative_pair_indices[fold_negative_rows["train"], 0].tolist()), \
            "a test lncRNA has training negatives"
        assert set(negative_pair_indices[fold_negative_rows["test"], 0].tolist()) <= test_lncrna_indices, \
            "a uniform test negative is no pair of a test lncRNA"

    build_random_splits.write_split_folder(leaf_split_dir, cold_start_split_dir, leaf_split_inputs,
                                           COLD_START_SPLIT_LABEL)
    index_dir = f"{cold_start_split_dir}/index"
    np.save(f"{index_dir}/positive_ij.npy", convert_to_node_ids(positive_pair_indices))
    np.save(f"{index_dir}/negative_ij.npy", convert_to_node_ids(negative_pair_indices))
    np.save(f"{index_dir}/positive5foldsidx.npy", np.array(positive_fold_indices), allow_pickle=True)
    np.save(f"{index_dir}/negative5foldsidx.npy", np.array(negative_fold_indices), allow_pickle=True)
    np.save(f"{index_dir}/negD_ij.npy", convert_to_node_ids(degree_matched_negative_indices))
    np.save(f"{index_dir}/val5foldsidx.npy",
            np.array([{"pos_pairs": convert_to_node_ids(validation_groups["pos_pairs"]),
                       "lnc": validation_groups["lnc"]} for validation_groups in validation_groups_by_fold],
                     dtype=object), allow_pickle=True)
    for fold_index, heuristic_negatives in enumerate(heuristic_negatives_by_fold):
        np.save(f"{index_dir}/negH_fold{fold_index + 1}.npy",
                np.column_stack([convert_to_node_ids(heuristic_negatives[:, :2]), heuristic_negatives[:, 2]]))
    split_report = {"source": leaf_split_inputs.source_name, "split": COLD_START_SPLIT_LABEL,
                    **build_random_splits.compute_split_report(
                        labelled_adjacency, leaf_split_inputs.disease_ancestor_matrix,
                        leaf_split_inputs.lncrna_mirna_adjacency, leaf_split_inputs.mirna_disease_adjacency,
                        leaf_split_inputs.disease_semantic_similarity, positive_pair_indices, negative_pair_indices,
                        positive_fold_indices, negative_fold_indices, degree_matched_negative_indices,
                        heuristic_negatives_by_fold)}
    with open(f"{index_dir}/split_report.json", "w") as report_file:
        json.dump(split_report, report_file, indent=1)

    fold_reports = split_report["folds"]
    degree_rule_aucs = {test_set_label: np.mean([fold_report[f"rule_auc_{test_set_label}"]["degree"]
                                                 for fold_report in fold_reports]) for test_set_label in "UDH"}
    old_split_check = build_random_splits.describe_old_index_check(build_random_splits.compare_with_old_index(
        OLD_COLD_START_SPLIT_INDEX_DIRS.get(cold_start_split_name), cold_start_split_dir), "cold-start")
    return (f"{cold_start_split_name}: {int(labelled_adjacency.sum())} positives of {len(lncrna_groups)} lncRNAs, "
            f"test positives per fold {[fold_report['test_pos'] for fold_report in fold_reports]}, "
            f"test lncRNAs per fold {[len(np.unique(positive_pair_indices[test_rows, 0])) for test_rows in test_rows_by_fold]}, "
            f"degree-rule AUC U {degree_rule_aucs['U']:.3f} D {degree_rule_aucs['D']:.3f} H {degree_rule_aucs['H']:.3f}"
            f" -> {cold_start_split_dir}{old_split_check}")


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("split_names", nargs="*",
                        help=f"splits to build (default: all of {list(COLD_START_SPLIT_SOURCES)})")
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
        build_random_splits.write_index_digests(digest_path, find_cold_start_split_dirs_by_name())
        sys.exit(0)
    if arguments.check_index_digests:
        sys.exit(build_random_splits.check_index_digests(digest_path, find_cold_start_split_dirs_by_name()))
    chosen_split_names = arguments.split_names or list(COLD_START_SPLIT_SOURCES)
    assert all(split_name in COLD_START_SPLIT_SOURCES for split_name in chosen_split_names), \
        list(COLD_START_SPLIT_SOURCES)
    ontology_graph = disease_ontology.load_disease_ontology_graph()
    for split_name in chosen_split_names:
        print(run_cold_start_split(split_name, ontology_graph), flush=True)
