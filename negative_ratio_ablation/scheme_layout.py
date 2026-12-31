"""Names and folders of a test-negative scheme (standard library only: every baseline environment imports it).

A scheme is one setting of the test negatives: test_negative_ratio negatives of each type per test positive (1:x) and
the heuristic top rate of the heuristic negatives. Everything of a scheme lives under one folder:

    cache/negative_ratio_ablation/ratio_<x>_heuristic_top_<percent>[_without_training_negatives]
                                 [_without_repeated_negatives]/
        test_negatives/<split>_fold<k>.npz       the scheme's test negatives (test_negative_schemes.py)
        test_negatives/<split>_report.json       their counts, duplicates and heuristics
        fold_inputs/<split>_fold<k>.npz          fold inputs in the format of published_baselines/fold_arrays.py
        results/<method>/<method>_<split>_seed<k>_fold<k>.{npz,json}   every method's test scores (fold_arrays format)
        old_repo_runs/                           the working folders of the old repo's baselines for this scheme
        logs/                                    one log per (method, split) command, and the run's summary

The scheme ratio_1_heuristic_top_10 is the reference: its test negatives are the splits' own, so its results reproduce
the reported ones.

Splits: LEAF_SPLIT_NAMES are the six leaf splits of the paper (--splits all). COMPLETED_LEAF_SPLIT_NAMES are the
sensitivity variants of the five direct-annotation splits (--splits completed): <dataset>_completed_leaf is the leaf
split of <dataset>_leaf after the true-path completion of its labels (every Disease-Ontology ancestor of a labelled
disease labelled too, as in the Fu split), built by build_completed_leaf_splits.py next to <dataset>_leaf.
UPDATED_LEAF_SPLIT_NAMES are the leaf splits of the v2026 updates of the four published direct-annotation datasets
(--splits updated): <dataset>_v2026_leaf, the same lncRNAs and diseases with the lncRNA-disease links of the newer
release of the database each was built from (published_baselines/build_updated_paper_datasets.py).
V2026_LEAF_SPLIT_NAMES are the six datasets at their v2026 version (--splits v2026): our Fu and Zhou splits (already
v2026) and the four updated ones. RANDOM_SPLIT_NAMES are the random splits of the same six v2026 datasets (--splits
random): <dataset>_v2026_random, the labels as recorded dealt into five folds at random, the protocol of the original
benchmarks (build_random_splits.py; no leaves, so no free pairs). COLD_START_SPLIT_NAMES are the cold-start lncRNA
splits of the same six (--splits cold_start): <dataset>_v2026_cs, every association of a test lncRNA in the test set
(build_cold_start_splits.py; no leaves, so no free pairs).
"""
import os

REPOSITORY_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ABLATION_DIR = os.path.dirname(os.path.abspath(__file__))
SCHEME_ROOT_DIR = os.path.join(REPOSITORY_ROOT, "cache", "negative_ratio_ablation")
DATASET_DIRS = (os.path.join(REPOSITORY_ROOT, "data", "our_dataset"),
                os.path.join(REPOSITORY_ROOT, "data", "paper_datasets"))
REFERENCE_TEST_NEGATIVE_RATIO = 1
REFERENCE_HEURISTIC_TOP_RATE = 0.10     # leaf_splits.HEURISTIC_TOP_RATE, the rate of the splits' own negatives
DEFAULT_MAX_SHORTFALL_RATE = 0.02   # a split is skipped when a fold's test set lacks more than this rate of its 1:x
SKIPPED_SPLIT_EXIT_CODE = 3         # test_negative_schemes.py exit code of a skipped split
LEAF_SPLIT_NAMES = ("dataset1_v2026_leaf", "dataset2_v2026_leaf", "lncrnadisease_benchmark_leaf", "mndr_benchmark_leaf",
                    "hgcmlda_dataset1_leaf", "hgcmlda_dataset2_leaf")
DIRECT_ANNOTATION_LEAF_SPLIT_NAMES = LEAF_SPLIT_NAMES[1:]   # labels as recorded, no true-path completion (all but Fu)


def build_completed_leaf_split_name(leaf_split_name):
    """<dataset>_completed_leaf of <dataset>_leaf."""
    assert leaf_split_name.endswith("_leaf"), leaf_split_name
    return leaf_split_name[:-len("_leaf")] + "_completed_leaf"


COMPLETED_LEAF_SPLIT_NAMES = tuple(build_completed_leaf_split_name(leaf_split_name)
                                   for leaf_split_name in DIRECT_ANNOTATION_LEAF_SPLIT_NAMES)
UPDATED_LEAF_SPLIT_NAMES = ("lncrnadisease_benchmark_v2026_leaf", "mndr_benchmark_v2026_leaf",
                            "hgcmlda_dataset1_v2026_leaf", "hgcmlda_dataset2_v2026_leaf")
V2026_LEAF_SPLIT_NAMES = LEAF_SPLIT_NAMES[:2] + UPDATED_LEAF_SPLIT_NAMES
RANDOM_SPLIT_NAMES = ("dataset1_v2026_random", "dataset2_v2026_random", "lncrnadisease_benchmark_v2026_random",
                      "mndr_benchmark_v2026_random", "hgcmlda_dataset1_v2026_random", "hgcmlda_dataset2_v2026_random")
COLD_START_SPLIT_NAMES = ("dataset1_v2026_cs", "dataset2_v2026_cs", "lncrnadisease_benchmark_v2026_cs",
                          "mndr_benchmark_v2026_cs", "hgcmlda_dataset1_v2026_cs", "hgcmlda_dataset2_v2026_cs")
ALL_SPLIT_NAMES = (LEAF_SPLIT_NAMES + COMPLETED_LEAF_SPLIT_NAMES + UPDATED_LEAF_SPLIT_NAMES + RANDOM_SPLIT_NAMES +
                   COLD_START_SPLIT_NAMES)


def choose_split_names(requested_split_names):
    """Split names of a --splits argument: "all" stands for LEAF_SPLIT_NAMES, "completed" for
    COMPLETED_LEAF_SPLIT_NAMES, "updated" for UPDATED_LEAF_SPLIT_NAMES, "v2026" for V2026_LEAF_SPLIT_NAMES, "random"
    for RANDOM_SPLIT_NAMES and "cold_start" for COLD_START_SPLIT_NAMES; other names are kept as given, in order,
    without repeats."""
    split_names = []
    split_names_by_keyword = {"all": LEAF_SPLIT_NAMES, "completed": COMPLETED_LEAF_SPLIT_NAMES,
                              "updated": UPDATED_LEAF_SPLIT_NAMES, "v2026": V2026_LEAF_SPLIT_NAMES,
                              "random": RANDOM_SPLIT_NAMES, "cold_start": COLD_START_SPLIT_NAMES}
    for requested_name in requested_split_names:
        expanded_names = split_names_by_keyword.get(requested_name, (requested_name,))
        split_names.extend(split_name for split_name in expanded_names if split_name not in split_names)
    return split_names


def build_scheme_name(test_negative_ratio, heuristic_top_rate, is_excluding_training_negatives=False,
                      is_dropping_repeated_negatives=False):
    """"ratio_<x>_heuristic_top_<percent>", e.g. ratio_5_heuristic_top_10 (the percent rounded to an integer, or to one
    decimal when it has one), with the suffix _without_training_negatives when no test negative may be a training
    negative, then _without_repeated_negatives when a test set keeps each negative pair once (test_negative_schemes.py).
    """
    heuristic_top_percent = round(100 * heuristic_top_rate, 1)
    percent_text = str(int(heuristic_top_percent)) if heuristic_top_percent.is_integer() else \
        str(heuristic_top_percent).replace(".", "_")
    suffix = (("_without_training_negatives" if is_excluding_training_negatives else "") +
              ("_without_repeated_negatives" if is_dropping_repeated_negatives else ""))
    return f"ratio_{int(test_negative_ratio)}_heuristic_top_{percent_text}{suffix}"


def is_reference_scheme(test_negative_ratio, heuristic_top_rate, is_excluding_training_negatives=False,
                        is_dropping_repeated_negatives=False):
    return (int(test_negative_ratio) == REFERENCE_TEST_NEGATIVE_RATIO and not is_excluding_training_negatives and
            not is_dropping_repeated_negatives and
            abs(heuristic_top_rate - REFERENCE_HEURISTIC_TOP_RATE) < 1e-12)


def build_scheme_dir(scheme_name):
    return os.path.join(SCHEME_ROOT_DIR, scheme_name)


def build_test_negative_dir(scheme_name):
    return os.path.join(build_scheme_dir(scheme_name), "test_negatives")


def build_fold_input_dir(scheme_name):
    return os.path.join(build_scheme_dir(scheme_name), "fold_inputs")


def build_result_dir(scheme_name):
    return os.path.join(build_scheme_dir(scheme_name), "results")


def build_old_repo_run_dir(scheme_name):
    return os.path.join(build_scheme_dir(scheme_name), "old_repo_runs")


def build_log_dir(scheme_name):
    return os.path.join(build_scheme_dir(scheme_name), "logs")


def load_test_negative_report(scheme_name, split_name):
    """The split's test_negatives/<split>_report.json of the scheme (test_negative_schemes.py), or None."""
    import json
    report_path = os.path.join(build_test_negative_dir(scheme_name), f"{split_name}_report.json")
    if not os.path.exists(report_path):
        return None
    with open(report_path) as report_file:
        return json.load(report_file)


def find_dataset_dir(split_name):
    """The data folder holding the split: data/our_dataset (our splits) or data/paper_datasets (published datasets).
    A random or cold-start split not built yet (RANDOM_SPLIT_NAMES, COLD_START_SPLIT_NAMES; they are not in git) gets
    the folder of its leaf split <dataset>_leaf, where build_random_splits.py and build_cold_start_splits.py write it,
    so that a dry run prints the commands of a split before it is built."""
    for dataset_dir in DATASET_DIRS:
        if os.path.isdir(os.path.join(dataset_dir, split_name)):
            return dataset_dir
    if split_name in RANDOM_SPLIT_NAMES + COLD_START_SPLIT_NAMES:
        return find_dataset_dir(split_name.rsplit("_", 1)[0] + "_leaf")
    raise FileNotFoundError(f"{split_name} is in neither of {DATASET_DIRS}")


def build_scheme_environment(scheme_name, split_name):
    """Environment variables that point the repository's code at the scheme, for a command run on split_name:
    ACIIDS_DATASET_DIR (config.DATASET_DIR), ACIIDS_TEST_NEGATIVE_DIR (dataset_files.build_pairs_by_set),
    ACIIDS_FOLD_INPUT_DIR and ACIIDS_RESULT_CACHE_DIR (published_baselines/fold_arrays.py), ACIIDS_OLD_REPO_RUN_DIR
    (published_baselines/old_repo_baselines.py), ACIIDS_SCHEME_NAME."""
    return {"ACIIDS_DATASET_DIR": find_dataset_dir(split_name),
            "ACIIDS_TEST_NEGATIVE_DIR": build_test_negative_dir(scheme_name),
            "ACIIDS_FOLD_INPUT_DIR": build_fold_input_dir(scheme_name),
            "ACIIDS_RESULT_CACHE_DIR": build_result_dir(scheme_name),
            "ACIIDS_OLD_REPO_RUN_DIR": build_old_repo_run_dir(scheme_name),
            "ACIIDS_SCHEME_NAME": scheme_name}
