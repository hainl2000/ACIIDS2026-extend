"""Shared code of the drivers that run a baseline of the old repo (../ACIIDS2026/experiments/run_<method>.py) without
editing it: run_old_repo_hgcgan.py, run_old_repo_mmhgan.py, run_old_repo_ldascgb.py, run_old_repo_ldagm_original.py.

The old runners write only AUC / AUPR (../ACIIDS2026/logs/<method>/*.json). The drivers record each test pair's score
through pass-through hooks and save it in the format of the published baselines (fold_arrays.save_fold_scores):

    cache/published_baselines/<method>/<method>_<split>_seed<k>_fold<k>.npz   <test set>_scores, <test set>_labels
                                                                       .json  AUC / AUPR of these scores

aligned with the pairs of the fold inputs (cache/published_baselines/fold_inputs/<split>_fold<k>.npz), the pairs every
other model is scored on. The old runners score the pairs of the old repo's data.fold_sets, which are the same pairs in
the same order (positives, then negatives; checked on every split). save_old_repo_fold_scores checks that the AUC of the
saved scores equals the AUC the old runner wrote for the same run, so a score file reproduces the number it reports.

A rerun overwrites the old runner's json: back_up_old_repo_result first copies it to
../ACIIDS2026/logs/<method>/before_score_rerun/, to compare the rerun with the earlier run.

Test-negative schemes (negative_ratio_ablation/): with ACIIDS_TEST_NEGATIVE_DIR set, install_test_negative_scheme makes
the old repo's data.load_split and data.fold_sets return the scheme's test negatives (U, D, H, MIX) with the same test
positives and the same training pairs, and with ACIIDS_OLD_REPO_RUN_DIR set, redirect_old_runner_outputs moves an old
runner's working and log folders under it, so that a scheme never reads or overwrites another's. ACIIDS_OLD_REPO_DIR
points at a copy of the old repo (negative_ratio_ablation/external/old_repo on a server).
"""
import contextlib
import fcntl
import importlib
import importlib.util
import json
import os
import shutil
import sys

import numpy as np

import fold_arrays

OLD_REPO_DIR = os.path.abspath(os.environ.get("ACIIDS_OLD_REPO_DIR", os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "../../ACIIDS2026")))
OLD_REPO_RESULT_BACKUP_FOLDER = "before_score_rerun"
AUC_TOLERANCE = 1e-9
TEST_NEGATIVE_DIR_VARIABLE = "ACIIDS_TEST_NEGATIVE_DIR"
OLD_REPO_RUN_DIR_VARIABLE = "ACIIDS_OLD_REPO_RUN_DIR"
BASELINE_DEVICE_VARIABLE = "ACIIDS_BASELINE_DEVICE"
TEST_SET_NAME_BY_PAPER_LABEL = {"U": "test_uniform", "D": "test_degree_matched", "H": "test_heuristic",
                                "MIX": "test_mixed"}
CODE_PREPARATION_LOCK_FILE_NAME = "baseline_code_preparation.lock"


def load_old_repo_script(script_name):
    """The old repo's experiments/<script_name>.py as a module, registered in sys.modules under its name (pickle, and so
    torch.save, looks its classes up there); its __main__ block does not run."""
    module_spec = importlib.util.spec_from_file_location(script_name, f"{OLD_REPO_DIR}/experiments/{script_name}.py")
    script_module = importlib.util.module_from_spec(module_spec)
    sys.modules[script_name] = script_module
    module_spec.loader.exec_module(script_module)
    return script_module


@contextlib.contextmanager
def hold_code_preparation_lock():
    """Hold the old repo's lock on preparing a baseline's code folder (cache/baseline_code_preparation.lock, one lock
    for every method, split and scheme). run_glalda.code_dir and run_mmhgan.code_dir copy the authors' code into
    cache/glalda_sized_<split>/ and cache/mmhgan_code_<split>/ (run_mmhgan also rewrites cache/mmhgan_cells/, shared by
    every split) without a lock, but run_ablation.py starts the five folds of a split as parallel processes. On a split
    whose copy did not exist yet, five GLALDA folds failed in the 2026-12-29 server run (four of hgcmlda_dataset1_v2026_leaf,
    one of hgcmlda_dataset2_v2026_leaf): one copied at the same time as another (FileExistsError), four found the copy
    and imported model.py before its size literals were replaced (shape error at their nn.Linear(1147, ...), 1147 being
    Fu's node count; model.py is the last file replaced, so a fold that reads it replaced reads every file replaced).
    Five processes calling code_dir at the same moment reproduce the race (GLALDA: FileExistsError in four of them,
    MMHGAN: in two). Under this lock the first process writes the copy and the others find it complete (checked: five
    processes, both methods, no error, and the copies equal those of the published splits with the same sizes). No
    result changes."""
    os.makedirs(f"{OLD_REPO_DIR}/cache", exist_ok=True)
    with open(f"{OLD_REPO_DIR}/cache/{CODE_PREPARATION_LOCK_FILE_NAME}", "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        yield


def is_paper_dataset_split(split_name):
    """True for a split of data/paper_datasets/ (linked into ../ACIIDS2026/our_dataset/): its basic/disease.csv is the
    table name,doid,doid_mapping_rule; the old repo's own splits have one DOID per line."""
    with open(f"{OLD_REPO_DIR}/our_dataset/{split_name}/basic/disease.csv", encoding="utf-8") as disease_file:
        return disease_file.readline().startswith("name,doid")


def back_up_old_repo_result(result_path):
    """Copy an old runner's json to <its folder>/before_score_rerun/ before a rerun overwrites it. Only the first copy
    is kept: a later rerun does not replace it."""
    if not os.path.exists(result_path):
        return
    backup_dir = os.path.join(os.path.dirname(result_path), OLD_REPO_RESULT_BACKUP_FOLDER)
    backup_path = os.path.join(backup_dir, os.path.basename(result_path))
    if not os.path.exists(backup_path):
        os.makedirs(backup_dir, exist_ok=True)
        shutil.copy2(result_path, backup_path)


def load_old_repo_result(result_path):
    with open(result_path, encoding="utf-8") as result_file:
        return json.load(result_file)


def look_up_pair_scores(fold_inputs, score_by_pair):
    """scores_by_set (fold-input order) of a run that scores each pair once: score_by_pair
    {(lncrna node id, disease node id): score}."""
    return {test_set_name: np.array([score_by_pair[(int(lncrna_node_id), int(disease_node_id))]
                                     for lncrna_node_id, disease_node_id in fold_inputs[f"{test_set_name}_pairs"]])
            for test_set_name in fold_arrays.TEST_SET_NAMES}


def check_pairs_match_fold_inputs(fold_inputs, test_set_name, positive_pairs, negative_pairs):
    """Assert that an old runner's test pairs (positives, then negatives) are the fold input's pairs, in order."""
    assert np.array_equal(np.vstack([positive_pairs, negative_pairs]), fold_inputs[f"{test_set_name}_pairs"]), \
        f"{test_set_name}: the old runner's pairs differ from the fold input's"


def load_scheme_test_negative_pairs(split_name, fold_index):
    """{"U" | "D" | "H" | "MIX": (n_negatives, 2) node ids} of the scheme in ACIIDS_TEST_NEGATIVE_DIR, or None."""
    test_negative_dir = os.environ.get(TEST_NEGATIVE_DIR_VARIABLE)
    if not test_negative_dir:
        return None
    with np.load(f"{test_negative_dir}/{split_name}_fold{fold_index + 1}.npz") as scheme_file:
        return {paper_label: scheme_file[test_set_name]
                for paper_label, test_set_name in TEST_SET_NAME_BY_PAPER_LABEL.items()}


def install_test_negative_scheme():
    """With ACIIDS_TEST_NEGATIVE_DIR set, the old repo's data module (imported here from OLD_REPO_DIR, which must lead
    sys.path) returns the scheme's test negatives: load_split its uniform ones in place of the split's, fold_sets every
    test set's (U, D, H, MIX) with the same test positives; the training pairs (fit, val, the training negatives) are
    the split's. Every old runner calls these two functions for its test pairs, and the drivers check the pairs against
    the scheme's fold inputs before saving a score. Does nothing without the variable."""
    if not os.environ.get(TEST_NEGATIVE_DIR_VARIABLE):
        return
    if OLD_REPO_DIR not in sys.path:
        sys.path.insert(0, OLD_REPO_DIR)
    old_data_module = importlib.import_module("data")
    assert os.path.realpath(os.path.dirname(old_data_module.__file__)) == os.path.realpath(OLD_REPO_DIR), \
        f"the module data was imported from {old_data_module.__file__}, not from the old repo"
    if getattr(old_data_module, "is_test_negative_scheme_installed", False):   # a driver loading a runner twice
        return
    old_data_module.is_test_negative_scheme_installed = True
    original_load_split, original_fold_sets = old_data_module.load_split, old_data_module.fold_sets

    def load_split_with_scheme(dataset, fold):
        (positive_pairs, positive_fold_indices, train_positive_pairs, train_negative_pairs, test_positive_pairs,
         _) = original_load_split(dataset, fold)
        return (positive_pairs, positive_fold_indices, train_positive_pairs, train_negative_pairs, test_positive_pairs,
                load_scheme_test_negative_pairs(dataset, fold)["U"])

    def fold_sets_with_scheme(dataset, fold, degree_matched_negative_pairs):
        pairs_by_set = original_fold_sets(dataset, fold, degree_matched_negative_pairs)
        test_positive_pairs = pairs_by_set["U"][0]
        for paper_label, negative_pairs in load_scheme_test_negative_pairs(dataset, fold).items():
            pairs_by_set[paper_label] = (test_positive_pairs, negative_pairs)
        return pairs_by_set
    old_data_module.load_split = load_split_with_scheme
    old_data_module.fold_sets = fold_sets_with_scheme


def redirect_old_runner_outputs(runner_module, method_name, attribute_names):
    """With ACIIDS_OLD_REPO_RUN_DIR set, each module attribute of attribute_names (an old runner's output folder, e.g.
    LOGS, RUNS) becomes <ACIIDS_OLD_REPO_RUN_DIR>/<method_name>/<attribute name in lower case>."""
    old_repo_run_dir = os.environ.get(OLD_REPO_RUN_DIR_VARIABLE)
    if not old_repo_run_dir:
        return
    for attribute_name in attribute_names:
        output_dir = os.path.join(old_repo_run_dir, method_name, attribute_name.lower())
        os.makedirs(output_dir, exist_ok=True)
        setattr(runner_module, attribute_name, output_dir)


def override_runner_setting(runner_module, attribute_name, environment_variable):
    """A module attribute of an old runner (an interpreter path of this Mac, e.g. run_ldascgb.OLD_ENV) set from the
    environment variable when it is set."""
    if os.environ.get(environment_variable):
        setattr(runner_module, attribute_name, os.environ[environment_variable])


def is_cuda_requested():
    """True when ACIIDS_BASELINE_DEVICE asks for a CUDA device (negative_ratio_ablation/run_ablation.py --device)."""
    return os.environ.get(BASELINE_DEVICE_VARIABLE, "cpu").startswith("cuda")


def save_old_repo_fold_scores(method_name, split_name, seed_index, fold_index, scores_by_set, old_repo_metrics_by_label,
                              run_details):
    """Save scores_by_set (fold-input order) with fold_arrays.save_fold_scores, after checking that each test set's AUC
    equals the old runner's (old_repo_metrics_by_label: {"U": {"auc": ...}, "D": ..., "H": ..., "MIX": ...})."""
    from sklearn.metrics import roc_auc_score
    fold_inputs = fold_arrays.load_fold_arrays(split_name, fold_index)
    for test_set_name in fold_arrays.TEST_SET_NAMES:
        paper_label = fold_arrays.PAPER_LABEL_BY_TEST_SET[test_set_name]
        saved_auc = roc_auc_score(fold_inputs[f"{test_set_name}_labels"], scores_by_set[test_set_name])
        old_repo_auc = old_repo_metrics_by_label[paper_label]["auc"]
        assert abs(saved_auc - old_repo_auc) <= AUC_TOLERANCE, \
            f"{method_name} {split_name} fold{fold_index + 1} {paper_label}: AUC {saved_auc} != old runner's {old_repo_auc}"
    return fold_arrays.save_fold_scores(method_name, split_name, seed_index, fold_index, scores_by_set, fold_inputs,
                                        run_details)
