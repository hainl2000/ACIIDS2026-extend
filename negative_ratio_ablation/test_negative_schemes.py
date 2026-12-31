"""Test negatives of a scheme: test_negative_ratio negatives of each type per test positive and a chosen heuristic top
rate, built on top of the split's own test negatives (project environment).

    python negative_ratio_ablation/test_negative_schemes.py <split> --test-negative-ratio X --heuristic-top-rate R
                                                            [--exclude-training-negatives] [--drop-repeated-negatives]
                                                            [--max-shortfall-rate 0.02] [--check-reference]
      -> cache/negative_ratio_ablation/<scheme>/test_negatives/<split>_fold<k>.npz, <split>_report.json
         cache/negative_ratio_ablation/<scheme>/fold_inputs/<split>_fold<k>.npz   (published_baselines/fold_arrays.py)
      exit code scheme_layout.SKIPPED_SPLIT_EXIT_CODE (3) when the split is skipped (see Shortfall below)

Only the test negatives change: the training pairs, the training graph and the test positives are the split's own, so
every model trains exactly as in the reported runs and a difference comes from the evaluation pairs alone.

Each test set of the scheme holds the split's own test negatives first, then the new ones (one more per test positive
in every round, test_negative_ratio - 1 rounds), so the reference scheme (1:1, top rate 0.10) is the split itself:
  uniform         drawn without replacement, in the order of one permutation (seeded per split and fold), among the
                  unknown pairs that are no free pair of the fold (leaf_splits: below a training leaf of the same
                  lncRNA), no test negative of the split and no training negative of the fold.
  degree_matched  per test positive (l, d) and round, a disease d' drawn with probability proportional to its degree
                  among the diseases not linked to l, not free for l in the fold, and used by no degree-matched negative
                  yet (the split's own ones, of every fold, included) nor by a training negative of l: the rule and the
                  fallbacks of leaf_splits.build_leaf_split.
  heuristic       per test positive and round, the rule of leaf_splits.draw_heuristic_negative_pairs with
                  heuristic_top_rate: the heuristics (3-path, miRNA path, semantic) in turn, a uniform draw among the top
                  rate of the remaining candidates (recomputed after every draw), degree fallback when no heuristic is
                  informative. At the split's own rate (0.10) the split's heuristic negatives stay and the new rounds
                  continue the same sequence; at another rate every heuristic negative is drawn anew (the first round
                  is then that rate's 1:1 set). Training negatives of the fold are never drawn.
  mixed           test_negative_ratio x n_test_positives negatives, a third from each of the three sets above, drawn as
                  dataset_files.build_pairs_by_set draws the split's own (seeds.compute_mixed_negative_seed).
When a lncRNA has no drawable disease left, a draw falls back to repeating one (as the split's own rules do); the
report counts the repeated pairs of every set.

Training negatives. The split's own rules keep a test uniform negative off the training uniform negatives but allow
every other test negative to be a training negative of the fold (uniform or degree-matched): on dataset1_v2026_leaf
fold 1, 663 of its 1381 heuristic test negatives are training negatives. By default the new negatives follow the
same rules, so a scheme differs from the reference only by its ratio and heuristic top rate. With
--exclude-training-negatives (scheme name suffix _without_training_negatives) no test negative is a training negative:
each of the split's own test negatives that is one is replaced by a new draw of its type for the same test positive
(a heuristic negative with the same heuristic turn, test index % 3), the others stay, and no new draw is one; the
report counts the overlaps of every set either way.

Repeated negatives. With --drop-repeated-negatives (scheme name suffix _without_repeated_negatives) each test set keeps
a negative pair once, at its first row: the repeats are dropped from the uniform, degree-matched and heuristic
negatives (with their heuristic ids). The mixed negatives are then drawn without a repeat
(draw_distinct_mixed_negative_pairs): the degree-matched third first, then the heuristic third among the pairs not
drawn yet, then the uniform third likewise, the uniform ones filling a degree-matched or heuristic shortfall, so the
mixed set holds exactly test_negative_ratio x n_test_positives negatives. A uniform, degree-matched or heuristic set
then holds up to its number of repeats fewer negatives than test_negative_ratio x n_test_positives; the report counts
the dropped rows of every set.

Shortfall. A test set's shortfall is test_negative_ratio x n_test_positives minus its number of distinct negative
pairs (its repeats, or the repeats dropped). A lncRNA cannot give more distinct degree-matched or heuristic negatives
than it has drawable diseases, so a high ratio leaves some test sets short. When a fold's test set lacks more than
--max-shortfall-rate (default scheme_layout.DEFAULT_MAX_SHORTFALL_RATE = 0.02) of its negatives, the split is skipped:
its test negatives and fold inputs of the scheme are removed (no method runs on it), its report says why
(is_skipped, max_fold_shortfall_rate) and the command exits with scheme_layout.SKIPPED_SPLIT_EXIT_CODE. The reference
scheme is never skipped.
"""
import argparse
import json
import os
import sys

ABLATION_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ABLATION_DIR)
import scheme_layout  # noqa: E402

TEST_SET_NAMES = ("test_uniform", "test_degree_matched", "test_heuristic", "test_mixed")
N_HEURISTICS = 3
DEGREE_FALLBACK_HEURISTIC_ID = 3
SCHEME_SEED_OFFSET = 7000      # the scheme generators' seeds: BASE_SEED + offset + 100 * fold + negative type


def build_free_pair_mask(completed_adjacency, leaf_pair_indices, leaf_fold_indices, disease_ancestor_matrix,
                         is_closed_under_ontology, fold_index):
    """(n_lncrnas, n_diseases) bool, the free pairs of the fold as leaf_splits.build_leaf_split computes them: below a
    training leaf of the same lncRNA, and, without the ontology closure, the unlabelled ancestors of a training leaf.
    leaf_pair_indices (n_leaves, 2) lncRNA and disease indices; leaf_fold_indices (n_leaves,)."""
    import numpy as np
    training_leaf_indices = leaf_pair_indices[leaf_fold_indices != fold_index]
    training_leaf_indicator = np.zeros(completed_adjacency.shape)
    training_leaf_indicator[training_leaf_indices[:, 0], training_leaf_indices[:, 1]] = 1.0
    free_pair_mask = (training_leaf_indicator @ disease_ancestor_matrix.T) > 0
    if not is_closed_under_ontology:
        free_pair_mask |= ((training_leaf_indicator @ disease_ancestor_matrix) > 0) & (completed_adjacency == 0)
    return free_pair_mask


def build_pair_mask(pair_indices, shape):
    import numpy as np
    pair_mask = np.zeros(shape, dtype=bool)
    if len(pair_indices):
        pair_mask[pair_indices[:, 0], pair_indices[:, 1]] = True
    return pair_mask


def draw_uniform_negative_indices(drawable_pair_mask, n_negatives, rng):
    """(n_negatives, 2) lncRNA and disease indices without replacement, in the order of one permutation of the drawable
    pairs (a longer draw starts with a shorter one); repeats only when fewer pairs are drawable than asked."""
    import numpy as np
    drawable_pair_indices = np.argwhere(drawable_pair_mask)
    permuted_pair_indices = drawable_pair_indices[rng.permutation(len(drawable_pair_indices))]
    if n_negatives <= len(permuted_pair_indices):
        return permuted_pair_indices[:n_negatives]
    repeated_rows = rng.choice(len(permuted_pair_indices), n_negatives - len(permuted_pair_indices), replace=True)
    return np.vstack([permuted_pair_indices, permuted_pair_indices[repeated_rows]])


def draw_degree_matched_negative_rounds(completed_adjacency, test_positive_indices, n_rounds, used_pair_mask,
                                        drawable_pair_mask, forbidden_pair_mask, rng):
    """(n_rounds * n_test_positives, 2) indices, round after round, one negative per test positive: leaf_splits'
    degree-matched rule and fallbacks, on drawable pairs, never a forbidden pair unless nothing else is left.
    used_pair_mask is updated in place."""
    import numpy as np
    n_diseases = completed_adjacency.shape[1]
    disease_degrees = completed_adjacency.sum(0)
    negative_indices = []
    for _ in range(n_rounds):
        for lncrna_index, _ in test_positive_indices:
            unlinked_disease_mask = (completed_adjacency[lncrna_index] == 0) & drawable_pair_mask[lncrna_index]
            candidate_disease_mask = ~used_pair_mask[lncrna_index] & drawable_pair_mask[lncrna_index]
            allowed_disease_mask = unlinked_disease_mask & ~forbidden_pair_mask[lncrna_index]
            for disease_weights in (disease_degrees * candidate_disease_mask, candidate_disease_mask.astype(float),
                                    disease_degrees * allowed_disease_mask, allowed_disease_mask.astype(float),
                                    unlinked_disease_mask.astype(float)):
                if disease_weights.sum() > 0:
                    break
            disease_index = rng.choice(n_diseases, p=disease_weights / disease_weights.sum())
            used_pair_mask[lncrna_index, disease_index] = True
            negative_indices.append((lncrna_index, disease_index))
    return np.array(negative_indices, dtype=int).reshape(-1, 2)


def draw_heuristic_negative_rounds(completed_adjacency, training_adjacency, lncrna_mirna_adjacency,
                                   mirna_disease_adjacency, disease_semantic_similarity, test_positive_indices, n_rounds,
                                   heuristic_top_rate, used_pair_mask, drawable_pair_mask, forbidden_pair_mask,
                                   first_test_index, rng, test_indices=None):
    """(n_rounds * n_test_positives, 3) lncRNA index, disease index, heuristic id: the rule of
    leaf_splits.draw_heuristic_negative_pairs with heuristic_top_rate instead of HEURISTIC_TOP_RATE, starting from
    used_pair_mask (updated in place) and from the heuristic turn of test index first_test_index; a lncRNA with no
    candidate left falls back to its unlinked drawable diseases that are not forbidden, then to any unlinked drawable
    one. With one round, top rate 0.10, used_pair_mask = the known links, no forbidden pair and first_test_index 0 it
    returns what draw_heuristic_negative_pairs returns for the same generator.
    test_indices (n_test_positives,), one round only: the test index of each test positive, whose heuristic turn
    (test index % 3 first) its draw takes, in place of first_test_index + its position; a redrawn split negative then
    keeps the heuristic turn of the negative it replaces."""
    import math

    import numpy as np

    import leaf_splits
    assert test_indices is None or (n_rounds == 1 and len(test_indices) == len(test_positive_indices))
    heuristic_scores = [(training_adjacency @ training_adjacency.T @ training_adjacency).astype(float),
                        lncrna_mirna_adjacency @ mirna_disease_adjacency,
                        leaf_splits._compute_max_semantic_similarity_to_known_diseases(training_adjacency,
                                                                                       disease_semantic_similarity)]
    n_diseases = completed_adjacency.shape[1]
    disease_degrees = completed_adjacency.sum(0)
    heuristic_negative_rows = []
    for round_index in range(n_rounds):
        for position, (lncrna_index, _) in enumerate(test_positive_indices):
            test_index = (first_test_index + round_index * len(test_positive_indices) + position
                          if test_indices is None else int(test_indices[position]))
            drawable_disease_mask = drawable_pair_mask[lncrna_index]
            candidate_disease_mask = ~used_pair_mask[lncrna_index] & drawable_disease_mask
            if not candidate_disease_mask.any():
                candidate_disease_mask = ((completed_adjacency[lncrna_index] == 0) & drawable_disease_mask &
                                          ~forbidden_pair_mask[lncrna_index])
                if not candidate_disease_mask.any():
                    candidate_disease_mask = (completed_adjacency[lncrna_index] == 0) & drawable_disease_mask
            drawn = None
            for turn in range(N_HEURISTICS):
                heuristic_index = (test_index + turn) % N_HEURISTICS
                candidate_scores = np.where(candidate_disease_mask, heuristic_scores[heuristic_index][lncrna_index],
                                            0.0)
                informative_disease_indices = np.flatnonzero(candidate_scores > 0)
                if len(informative_disease_indices):
                    n_top_diseases = max(1, int(math.ceil(heuristic_top_rate * candidate_disease_mask.sum())))
                    top_disease_indices = informative_disease_indices[np.argsort(
                        -candidate_scores[informative_disease_indices])][:n_top_diseases]
                    drawn = (rng.choice(top_disease_indices), heuristic_index)
                    break
            if drawn is None:
                disease_weights = (disease_degrees * candidate_disease_mask
                                   if (disease_degrees * candidate_disease_mask).sum() > 0
                                   else candidate_disease_mask.astype(float))
                drawn = (rng.choice(n_diseases, p=disease_weights / disease_weights.sum()),
                         DEGREE_FALLBACK_HEURISTIC_ID)
            used_pair_mask[lncrna_index, drawn[0]] = True
            heuristic_negative_rows.append((lncrna_index, drawn[0], drawn[1]))
    return np.array(heuristic_negative_rows, dtype=int).reshape(-1, 3)


def draw_mixed_negative_pairs(negative_pairs_by_type, n_negatives, fold_index):
    """n_negatives node-id pairs, a third (the first types one more each for the remainder) from each of the uniform,
    degree-matched and heuristic test negatives, drawn as dataset_files.build_pairs_by_set draws the split's own."""
    import numpy as np

    import seeds
    rng = np.random.default_rng(seeds.compute_mixed_negative_seed(fold_index))
    n_negatives_by_type = [n_negatives // 3 + (1 if type_index < n_negatives % 3 else 0) for type_index in range(3)]
    return np.vstack([negative_pairs[rng.choice(len(negative_pairs), n_type_negatives, replace=False)]
                      for negative_pairs, n_type_negatives in zip(negative_pairs_by_type, n_negatives_by_type)])


def draw_distinct_mixed_negative_pairs(negative_pairs_by_type, n_negatives, fold_index):
    """((n_negatives, 2) node ids, n_filled_by_uniform): the mixed negatives without a repeated pair. Of the uniform,
    degree-matched and heuristic test negatives (negative_pairs_by_type, in that order) each gives a third (the first
    types one more each for the remainder), drawn in the order degree-matched, heuristic, uniform, each among its pairs
    not drawn yet; a degree-matched or heuristic shortfall is filled with more uniform ones (n_filled_by_uniform).
    Fewer than n_negatives only when the uniform ones run out too. Rows come out uniform, degree-matched, heuristic."""
    import numpy as np

    import seeds
    rng = np.random.default_rng(seeds.compute_mixed_negative_seed(fold_index))
    n_negatives_by_type = [n_negatives // 3 + (1 if type_index < n_negatives % 3 else 0) for type_index in range(3)]
    drawn_pairs, drawn_pairs_by_type, n_filled_by_uniform = set(), [None, None, None], 0
    for type_index in (1, 2, 0):
        negative_pairs = negative_pairs_by_type[type_index]
        fresh_rows = np.array([row for row in find_first_occurrence_rows(negative_pairs)
                               if tuple(negative_pairs[row].tolist()) not in drawn_pairs], dtype=int)
        n_wanted = n_negatives_by_type[type_index] + (n_filled_by_uniform if type_index == 0 else 0)
        if type_index != 0 and len(fresh_rows) < n_wanted:
            n_filled_by_uniform += n_wanted - len(fresh_rows)
        n_drawn = min(n_wanted, len(fresh_rows))
        type_pairs = negative_pairs[fresh_rows[rng.choice(len(fresh_rows), n_drawn, replace=False)]]
        drawn_pairs |= {tuple(pair) for pair in type_pairs.tolist()}
        drawn_pairs_by_type[type_index] = type_pairs.reshape(-1, 2)
    return np.vstack(drawn_pairs_by_type), n_filled_by_uniform


def find_first_occurrence_rows(pairs):
    """Sorted row indices of the first occurrence of every distinct pair of pairs (n_pairs, 2)."""
    import numpy as np
    if not len(pairs):
        return np.array([], dtype=int)
    return np.sort(np.unique(pairs, axis=0, return_index=True)[1])


def count_repeated_pairs(pairs):
    return int(len(pairs) - len({(int(lncrna_node_id), int(disease_node_id)) for lncrna_node_id, disease_node_id
                                 in pairs}))


def build_split_test_negatives(split_name, test_negative_ratio, heuristic_top_rate,
                               is_excluding_training_negatives=False, is_dropping_repeated_negatives=False,
                               max_shortfall_rate=scheme_layout.DEFAULT_MAX_SHORTFALL_RATE):
    """{fold index: {test set name: (n, 2) node ids}} and the split's report, for the scheme. The report's is_skipped
    says the split is skipped: a fold's test set lacks more than max_shortfall_rate of its negatives (never for the
    reference scheme). config.DATASET_DIR must be the split's data folder."""
    import numpy as np

    import config
    import dataset_files
    import disease_ontology
    import leaf_splits

    completed_adjacency = dataset_files.load_association_matrices(split_name)[0].astype(int)
    lncrna_mirna_adjacency, mirna_disease_adjacency = dataset_files.load_association_matrices(split_name)[1:]
    n_lncrnas, n_diseases = completed_adjacency.shape
    index_dir = f"{config.DATASET_DIR}/{split_name}/index"
    with open(f"{index_dir}/split_report.json") as report_file:
        is_closed_under_ontology = json.load(report_file)["split"] == "leaf (P2x)"
    disease_ontology_graph = disease_ontology.load_disease_ontology_graph()
    if dataset_files.has_disease_doid_table(split_name):
        disease_ancestor_matrix = leaf_splits.build_disease_ancestor_matrix_from_doids(
            dataset_files.load_disease_doids(split_name), disease_ontology_graph)
    else:
        disease_ancestor_matrix = disease_ontology.build_disease_ancestor_matrix(
            dataset_files.load_disease_names(split_name), disease_ontology_graph)
    has_leaf_pairs = os.path.exists(f"{index_dir}/leaves.npy")      # a random split (build_random_splits.py) has none
    if has_leaf_pairs:
        leaf_rows = np.load(f"{index_dir}/leaves.npy")               # lncRNA node id, disease node id, fold index
        leaf_pair_indices = np.column_stack([leaf_rows[:, 0], leaf_rows[:, 1] - n_lncrnas])
    degree_matched_negative_pairs = dataset_files.load_degree_matched_negative_pairs(split_name)
    disease_semantic_similarity = np.load(f"{config.DATASET_DIR}/{split_name}/multi_similarities/"
                                          f"di_semantic_similarity.npy")
    is_reference = scheme_layout.is_reference_scheme(test_negative_ratio, heuristic_top_rate,
                                                     is_excluding_training_negatives, is_dropping_repeated_negatives)
    is_own_heuristic_rate = abs(heuristic_top_rate - scheme_layout.REFERENCE_HEURISTIC_TOP_RATE) < 1e-12
    shape = completed_adjacency.shape

    def convert_to_indices(pairs):
        return np.column_stack([pairs[:, 0], pairs[:, 1] - n_lncrnas]).astype(int)

    def convert_to_node_ids(pair_indices):
        return np.column_stack([pair_indices[:, 0], pair_indices[:, 1] + n_lncrnas]).astype(int)

    test_negative_pairs_by_fold, fold_reports = {}, []
    for fold_index in range(dataset_files.load_n_folds(split_name)):
        pairs_by_set, labels_by_set = dataset_files.build_pairs_by_set(split_name, fold_index,
                                                                       degree_matched_negative_pairs)
        own_negative_pairs_by_set = {set_name: pairs_by_set[set_name][labels_by_set[set_name] == 0]
                                     for set_name in TEST_SET_NAMES}
        test_positive_pairs = pairs_by_set["test_uniform"][labels_by_set["test_uniform"] == 1]
        test_positive_indices = convert_to_indices(test_positive_pairs)
        n_test_positives = len(test_positive_pairs)
        fold_pairs = dataset_files.load_fold_pairs(split_name, fold_index)
        train_rows = fold_pairs.positive_fold_indices[fold_index]["train"]
        training_negative_pairs = np.vstack([fold_pairs.train_uniform_negative_pairs,
                                             degree_matched_negative_pairs[train_rows]])
        training_negative_mask = build_pair_mask(convert_to_indices(training_negative_pairs), shape)
        free_pair_mask = (build_free_pair_mask(completed_adjacency, leaf_pair_indices, leaf_rows[:, 2],
                                               disease_ancestor_matrix, is_closed_under_ontology, fold_index)
                          if has_leaf_pairs else np.zeros(shape, dtype=bool))       # no free pairs without leaves
        for set_name in ("test_uniform", "test_degree_matched", "test_heuristic"):   # drawn among non-free pairs
            own_indices = convert_to_indices(own_negative_pairs_by_set[set_name])
            assert not free_pair_mask[own_indices[:, 0], own_indices[:, 1]].any(), \
                f"{split_name} fold{fold_index + 1}: a {set_name} negative is a free pair of the rebuilt mask"
        for set_name in TEST_SET_NAMES:
            own_indices = convert_to_indices(own_negative_pairs_by_set[set_name])
            assert completed_adjacency[own_indices[:, 0], own_indices[:, 1]].sum() == 0
        drawable_pair_mask = ~free_pair_mask
        n_extra_rounds = int(test_negative_ratio) - 1
        own_heuristic_rows = np.load(f"{index_dir}/negH_fold{fold_index + 1}.npy")
        n_dropped_repeats_by_set = {set_name: 0 for set_name in TEST_SET_NAMES}
        n_mixed_filled_by_uniform = 0
        if is_reference:
            negative_pairs_by_set = dict(own_negative_pairs_by_set)
            heuristic_ids = own_heuristic_rows[:, 2]
        else:
            seed_base = config.BASE_SEED + SCHEME_SEED_OFFSET + 100 * fold_index
            # the split's rules: a test uniform negative is never a training uniform one; every other overlap with
            # a training negative is allowed, unless is_excluding_training_negatives
            excluded_pair_mask = (training_negative_mask if is_excluding_training_negatives
                                  else np.zeros(shape, dtype=bool))
            training_uniform_negative_mask = build_pair_mask(
                convert_to_indices(fold_pairs.train_uniform_negative_pairs), shape)
            own_indices_by_set = {set_name: convert_to_indices(own_negative_pairs_by_set[set_name])
                                  for set_name in ("test_uniform", "test_degree_matched", "test_heuristic")}
            replaced_rows_by_set = {set_name: (np.flatnonzero(excluded_pair_mask[own_indices[:, 0], own_indices[:, 1]])
                                               if is_excluding_training_negatives else np.array([], dtype=int))
                                    for set_name, own_indices in own_indices_by_set.items()}
            uniform_drawable_mask = ((completed_adjacency == 0) & drawable_pair_mask & ~training_uniform_negative_mask
                                     & ~excluded_pair_mask & ~build_pair_mask(own_indices_by_set["test_uniform"],
                                                                              shape))
            n_replaced_uniform = len(replaced_rows_by_set["test_uniform"])
            new_uniform_indices = draw_uniform_negative_indices(
                uniform_drawable_mask, n_replaced_uniform + n_extra_rounds * n_test_positives,
                np.random.default_rng(seed_base + 1))
            uniform_indices = own_indices_by_set["test_uniform"].copy()
            uniform_indices[replaced_rows_by_set["test_uniform"]] = new_uniform_indices[:n_replaced_uniform]
            uniform_indices = np.vstack([uniform_indices, new_uniform_indices[n_replaced_uniform:]])
            degree_used_mask = ((completed_adjacency > 0) | excluded_pair_mask |
                                build_pair_mask(convert_to_indices(degree_matched_negative_pairs), shape))
            degree_rng = np.random.default_rng(seed_base + 2)
            degree_indices = own_indices_by_set["test_degree_matched"].copy()
            replaced_degree_rows = replaced_rows_by_set["test_degree_matched"]
            degree_indices[replaced_degree_rows] = draw_degree_matched_negative_rounds(
                completed_adjacency, test_positive_indices[replaced_degree_rows], 1, degree_used_mask,
                drawable_pair_mask, excluded_pair_mask, degree_rng)
            degree_indices = np.vstack([degree_indices, draw_degree_matched_negative_rounds(
                completed_adjacency, test_positive_indices, n_extra_rounds, degree_used_mask, drawable_pair_mask,
                excluded_pair_mask, degree_rng)])
            training_adjacency = completed_adjacency.copy()
            training_adjacency[test_positive_indices[:, 0], test_positive_indices[:, 1]] = 0
            heuristic_inputs = (completed_adjacency, training_adjacency, lncrna_mirna_adjacency,
                                mirna_disease_adjacency, disease_semantic_similarity)
            heuristic_rng = np.random.default_rng(seed_base + 3)
            if is_own_heuristic_rate:
                heuristic_used_mask = ((completed_adjacency > 0) | excluded_pair_mask |
                                       build_pair_mask(own_indices_by_set["test_heuristic"], shape))
                heuristic_rows = np.column_stack([own_indices_by_set["test_heuristic"], own_heuristic_rows[:, 2]])
                replaced_heuristic_rows = replaced_rows_by_set["test_heuristic"]
                heuristic_rows[replaced_heuristic_rows] = draw_heuristic_negative_rounds(
                    *heuristic_inputs, test_positive_indices[replaced_heuristic_rows], 1, heuristic_top_rate,
                    heuristic_used_mask, drawable_pair_mask, excluded_pair_mask, 0, heuristic_rng,
                    test_indices=replaced_heuristic_rows)
                heuristic_rows = np.vstack([heuristic_rows, draw_heuristic_negative_rounds(
                    *heuristic_inputs, test_positive_indices, n_extra_rounds, heuristic_top_rate, heuristic_used_mask,
                    drawable_pair_mask, excluded_pair_mask, n_test_positives, heuristic_rng)])
            else:
                heuristic_rows = draw_heuristic_negative_rounds(
                    *heuristic_inputs, test_positive_indices, int(test_negative_ratio), heuristic_top_rate,
                    (completed_adjacency > 0) | excluded_pair_mask, drawable_pair_mask, excluded_pair_mask, 0,
                    heuristic_rng)
            heuristic_ids = heuristic_rows[:, 2]
            negative_pairs_by_set = {"test_uniform": convert_to_node_ids(uniform_indices),
                                     "test_degree_matched": convert_to_node_ids(degree_indices),
                                     "test_heuristic": convert_to_node_ids(heuristic_rows[:, :2])}
            if is_dropping_repeated_negatives:
                for set_name in ("test_uniform", "test_degree_matched", "test_heuristic"):
                    kept_rows = find_first_occurrence_rows(negative_pairs_by_set[set_name])
                    n_dropped_repeats_by_set[set_name] = len(negative_pairs_by_set[set_name]) - len(kept_rows)
                    negative_pairs_by_set[set_name] = negative_pairs_by_set[set_name][kept_rows]
                    if set_name == "test_heuristic":
                        heuristic_ids = heuristic_ids[kept_rows]
            typed_negative_pairs = [negative_pairs_by_set[set_name] for set_name in ("test_uniform",
                                                                                     "test_degree_matched",
                                                                                     "test_heuristic")]
            if is_dropping_repeated_negatives:
                negative_pairs_by_set["test_mixed"], n_mixed_filled_by_uniform = draw_distinct_mixed_negative_pairs(
                    typed_negative_pairs, int(test_negative_ratio) * n_test_positives, fold_index)
            else:
                negative_pairs_by_set["test_mixed"] = draw_mixed_negative_pairs(
                    typed_negative_pairs, int(test_negative_ratio) * n_test_positives, fold_index)
        n_needed = int(test_negative_ratio) * n_test_positives
        for set_name, negative_pairs in negative_pairs_by_set.items():
            if set_name != "test_mixed":
                assert len(negative_pairs) + n_dropped_repeats_by_set[set_name] == n_needed, set_name
            if is_dropping_repeated_negatives:
                assert count_repeated_pairs(negative_pairs) == 0, set_name
            negative_indices = convert_to_indices(negative_pairs)
            assert completed_adjacency[negative_indices[:, 0], negative_indices[:, 1]].sum() == 0, \
                f"{split_name} fold{fold_index + 1}: a {set_name} negative is a known association"
        test_negative_pairs_by_fold[fold_index] = {**negative_pairs_by_set, "test_heuristic_ids": heuristic_ids}
        fold_reports.append({
            "fold": fold_index + 1, "n_test_positives": n_test_positives,
            "n_negatives_by_set": {set_name: int(len(negative_pairs_by_set[set_name])) for set_name in TEST_SET_NAMES},
            "repeated_pairs_by_set": {set_name: count_repeated_pairs(negative_pairs_by_set[set_name])
                                      for set_name in TEST_SET_NAMES},
            "dropped_repeated_pairs_by_set": {set_name: int(n_dropped_repeats_by_set[set_name])
                                              for set_name in TEST_SET_NAMES},
            "shortfall_by_set": {set_name: int(n_needed - len(find_first_occurrence_rows(
                negative_pairs_by_set[set_name]))) for set_name in TEST_SET_NAMES},
            "mixed_negatives_filled_by_uniform": int(n_mixed_filled_by_uniform),
            "training_negatives_among_test_negatives_by_set": {
                set_name: int(training_negative_mask[tuple(convert_to_indices(negative_pairs_by_set[set_name]).T)]
                              .sum()) for set_name in TEST_SET_NAMES},
            "heuristic_id_counts": {name: int((heuristic_ids == heuristic_id).sum()) for heuristic_id, name
                                    in enumerate(leaf_splits.HEURISTIC_NAMES)}})
    split_report = {"split": split_name, "test_negative_ratio": int(test_negative_ratio),
                    "heuristic_top_rate": heuristic_top_rate, "is_reference": is_reference,
                    "is_excluding_training_negatives": is_excluding_training_negatives,
                    "is_dropping_repeated_negatives": is_dropping_repeated_negatives,
                    "is_closed_under_ontology": is_closed_under_ontology, "folds": fold_reports}
    max_fold_shortfall_rate = max(fold_report["shortfall_by_set"][set_name] /
                                  (int(test_negative_ratio) * fold_report["n_test_positives"])
                                  for fold_report in fold_reports for set_name in TEST_SET_NAMES)
    split_report.update({"max_shortfall_rate": max_shortfall_rate, "max_fold_shortfall_rate": max_fold_shortfall_rate,
                         "is_skipped": bool(not is_reference and max_fold_shortfall_rate > max_shortfall_rate)})
    return test_negative_pairs_by_fold, split_report


def remove_split_scheme_files(split_name, scheme_name):
    """Remove the split's test negatives and fold inputs of the scheme (<split>_fold<k>.npz), so that no method runs
    on a skipped split."""
    import glob
    for scheme_dir in (scheme_layout.build_test_negative_dir(scheme_name),
                       scheme_layout.build_fold_input_dir(scheme_name)):
        for fold_file_path in glob.glob(os.path.join(scheme_dir, f"{split_name}_fold*.npz")):
            os.remove(fold_file_path)


def write_split_test_negatives(split_name, test_negative_ratio, heuristic_top_rate,
                               is_excluding_training_negatives=False, is_dropping_repeated_negatives=False,
                               max_shortfall_rate=scheme_layout.DEFAULT_MAX_SHORTFALL_RATE):
    """Write the scheme's test negatives of the split and its report. Returns (scheme name, is_skipped); a skipped
    split gets only its report, and its earlier files of the scheme are removed. config.DATASET_DIR must be the
    split's data folder (ACIIDS_DATASET_DIR)."""
    import numpy as np
    scheme_name = scheme_layout.build_scheme_name(test_negative_ratio, heuristic_top_rate,
                                                  is_excluding_training_negatives, is_dropping_repeated_negatives)
    test_negative_dir = scheme_layout.build_test_negative_dir(scheme_name)
    os.makedirs(test_negative_dir, exist_ok=True)
    test_negative_pairs_by_fold, split_report = build_split_test_negatives(
        split_name, test_negative_ratio, heuristic_top_rate, is_excluding_training_negatives,
        is_dropping_repeated_negatives, max_shortfall_rate)
    if split_report["is_skipped"]:
        remove_split_scheme_files(split_name, scheme_name)
    else:
        for fold_index, negative_pairs_by_set in test_negative_pairs_by_fold.items():
            np.savez(os.path.join(test_negative_dir, f"{split_name}_fold{fold_index + 1}.npz"),
                     **negative_pairs_by_set)
    with open(os.path.join(test_negative_dir, f"{split_name}_report.json"), "w") as report_file:
        json.dump(split_report, report_file, indent=1)
    for fold_report in split_report["folds"]:
        print(f"  {scheme_name} {split_name} fold{fold_report['fold']}: {fold_report['n_test_positives']} test "
              f"positives; negatives " + " ".join(f"{set_name.replace('test_', '')} {count}"
                                                  for set_name, count in fold_report["n_negatives_by_set"].items()) +
              "; repeated " + " ".join(f"{set_name.replace('test_', '')} {count}"
                                       for set_name, count in fold_report["repeated_pairs_by_set"].items()) +
              "; dropped repeats " + " ".join(f"{set_name.replace('test_', '')} {count}" for set_name, count
                                              in fold_report["dropped_repeated_pairs_by_set"].items()) +
              "; shortfall " + " ".join(f"{set_name.replace('test_', '')} {count}" for set_name, count
                                        in fold_report["shortfall_by_set"].items()),
              flush=True)
    if split_report["is_skipped"]:
        print(f"SKIPPED {split_name} for {scheme_name}: a fold's test set lacks "
              f"{split_report['max_fold_shortfall_rate']:.2%} of its 1:{int(test_negative_ratio)} negatives, more than "
              f"the {max_shortfall_rate:.2%} allowed (--max-shortfall-rate); no test negatives or fold inputs written",
              flush=True)
    return scheme_name, split_report["is_skipped"]


def build_scheme_fold_inputs(split_name, scheme_name):
    """published_baselines/build_fold_arrays.py of the split, its test pairs read from the scheme. The environment
    variables of scheme_layout.build_scheme_environment must be set before fold_arrays is imported."""
    sys.path.insert(0, os.path.join(scheme_layout.REPOSITORY_ROOT, "published_baselines"))
    import build_fold_arrays
    import fold_arrays
    assert os.path.abspath(fold_arrays.FOLD_INPUT_DIR) == os.path.abspath(scheme_layout.build_fold_input_dir(
        scheme_name)), "set ACIIDS_FOLD_INPUT_DIR before importing fold_arrays"
    build_fold_arrays.build_split_fold_arrays(split_name)


def check_reference_fold_inputs(split_name, scheme_name):
    """True when the reference scheme's fold inputs equal the reported runs' (cache/published_baselines/fold_inputs/),
    array by array."""
    import numpy as np
    reference_dir = os.path.join(scheme_layout.REPOSITORY_ROOT, "cache", "published_baselines", "fold_inputs")
    is_every_array_equal = True
    for fold_number in range(1, 6):
        reported_path = os.path.join(reference_dir, f"{split_name}_fold{fold_number}.npz")
        if not os.path.exists(reported_path):
            print(f"  no reported fold input {reported_path}: not compared", flush=True)
            return None
        with np.load(reported_path) as reported_file, \
                np.load(os.path.join(scheme_layout.build_fold_input_dir(scheme_name),
                                     f"{split_name}_fold{fold_number}.npz")) as scheme_file:
            for key in reported_file.files:
                is_equal = np.array_equal(reported_file[key], scheme_file[key])
                is_every_array_equal &= is_equal
                if not is_equal:
                    print(f"  {split_name} fold{fold_number} {key}: DIFFERENT", flush=True)
    print(f"  {split_name}: reference fold inputs {'equal to' if is_every_array_equal else 'DIFFERENT from'} the "
          f"reported ones", flush=True)
    return is_every_array_equal


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("split_name")
    parser.add_argument("--test-negative-ratio", type=int, default=scheme_layout.REFERENCE_TEST_NEGATIVE_RATIO)
    parser.add_argument("--heuristic-top-rate", type=float, default=scheme_layout.REFERENCE_HEURISTIC_TOP_RATE)
    parser.add_argument("--exclude-training-negatives", action="store_true",
                        help="no test negative is a training negative (scheme suffix _without_training_negatives)")
    parser.add_argument("--drop-repeated-negatives", action="store_true",
                        help="each test set keeps a negative pair once (scheme suffix _without_repeated_negatives)")
    parser.add_argument("--max-shortfall-rate", type=float, default=scheme_layout.DEFAULT_MAX_SHORTFALL_RATE,
                        help="skip the split when a fold's test set lacks more than this rate of its negatives")
    parser.add_argument("--check-reference", action="store_true",
                        help="compare the reference scheme's fold inputs with the reported ones")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_arguments()
    scheme_name = scheme_layout.build_scheme_name(arguments.test_negative_ratio, arguments.heuristic_top_rate,
                                                  arguments.exclude_training_negatives,
                                                  arguments.drop_repeated_negatives)
    os.environ.update(scheme_layout.build_scheme_environment(scheme_name, arguments.split_name))
    scheme_environment_test_negative_dir = os.environ.pop("ACIIDS_TEST_NEGATIVE_DIR")   # the split's own negatives first
    sys.path.insert(0, scheme_layout.REPOSITORY_ROOT)
    os.chdir(scheme_layout.REPOSITORY_ROOT)
    _, is_skipped = write_split_test_negatives(arguments.split_name, arguments.test_negative_ratio,
                                               arguments.heuristic_top_rate, arguments.exclude_training_negatives,
                                               arguments.drop_repeated_negatives, arguments.max_shortfall_rate)
    if is_skipped:
        sys.exit(scheme_layout.SKIPPED_SPLIT_EXIT_CODE)
    os.environ["ACIIDS_TEST_NEGATIVE_DIR"] = scheme_environment_test_negative_dir
    build_scheme_fold_inputs(arguments.split_name, scheme_name)
    if arguments.check_reference and scheme_layout.is_reference_scheme(
            arguments.test_negative_ratio, arguments.heuristic_top_rate, arguments.exclude_training_negatives,
            arguments.drop_repeated_negatives):
        sys.exit(0 if check_reference_fold_inputs(arguments.split_name, scheme_name) is not False else 1)
