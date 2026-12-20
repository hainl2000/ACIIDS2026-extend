"""LDA-SCGB through the old repo's runner (../ACIIDS2026/experiments/run_ldascgb.py; its docstring lists the changes
made to run the authors' scripts), with the test scores saved (old_repo_baselines.py), without editing the old repo.

    /opt/homebrew/anaconda3/envs/conda_improved_aciids/bin/python published_baselines/run_old_repo_ldascgb.py \
        <split> <seed> [fold index]
      project env: run_ldascgb.build (the old runner's fold arrays, cache/ldascgb_runs/<split>_paper_f<fold>.npz), then
      the same command in the runner's OLD_ENV (conda_ldascgb, the authors' library versions): run_fold of each fold
      whose scores are not saved yet (or of the fold given)
      -> ../ACIIDS2026/logs/ldascgb/<split>_paper_s<seed>_f<fold>.json     AUC / AUPR, as the old runner writes them
         cache/published_baselines/ldascgb/ldascgb_<split>_seed<k>_fold<k>.{npz,json}

A paper split must be linked into ../ACIIDS2026/our_dataset/. run_fold fits their cgb_clf once, then calls predict_proba
once per test set, in the order U, D, H, MIX, on the pairs of the fold arrays (positives, then negatives). The hook
replaces model.cgb.cgb_clf with a subclass whose predict_proba records its output once the fit is done.

One change on top of the old runner's: numpy's global generator is seeded with the runner's fold seed
(config.SEED + fold + 1000 * seed) before run_fold. Their matrix_svd.py calls svds without a starting vector, which
scipy 1.10 draws from that generator; the old runner seeds it only after the SVD, so its runs differ (fold 1 of
lncrnadisease_benchmark_leaf, three runs: MIX AUC 0.6985, 0.7060, 0.7044). Seeded, a run gives the same scores every
time. The seed before the shuffle and the trees is the runner's, unchanged.
"""
import importlib
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import fold_arrays
import old_repo_baselines

METHOD_NAME = "ldascgb"


def install_score_recorder(ldascgb_runner, positive_class_probabilities_by_call):
    """Replace model.cgb.cgb_clf (their classifier) with a subclass that appends the positive-class probabilities of
    every predict_proba call after its fit to positive_class_probabilities_by_call."""
    sys.path.insert(0, ldascgb_runner.extract())
    cgb_module = importlib.import_module("model.cgb")
    cgb_classifier_class = cgb_module.cgb_clf
    fitted_classifiers = []

    class RecordingCgbClassifier(cgb_classifier_class):
        def fit(self, *fit_arguments, **fit_keyword_arguments):
            fitted_classifier = super().fit(*fit_arguments, **fit_keyword_arguments)
            fitted_classifiers.append(self)
            return fitted_classifier

        def predict_proba(self, features):
            probabilities = super().predict_proba(features)
            if self in fitted_classifiers:
                positive_class_probabilities_by_call.append(np.asarray(probabilities)[:, 1].copy())
            return probabilities
    cgb_module.cgb_clf = RecordingCgbClassifier


def compute_ldascgb_fold_seed(ldascgb_runner, seed_index, fold_index):
    """The seed run_fold gives numpy before the shuffle (config.SEED + fold + 1000 * seed)."""
    return ldascgb_runner.config.SEED + fold_index + 1000 * seed_index


def run_ldascgb_fold_with_scores(ldascgb_runner, split_name, seed_index, fold_index,
                                 positive_class_probabilities_by_call):
    """run_ldascgb.run_fold of one fold, then its scores saved (positive_class_probabilities_by_call: the list
    install_score_recorder fills)."""
    result_path = f"{ldascgb_runner.LOGS}/{split_name}_paper_s{seed_index}_f{fold_index}.json"
    old_repo_baselines.back_up_old_repo_result(result_path)
    positive_class_probabilities_by_call.clear()
    np.random.seed(compute_ldascgb_fold_seed(ldascgb_runner, seed_index, fold_index))   # svds' starting vector
    ldascgb_runner.run_fold(split_name, seed_index, fold_index)
    fold_record = old_repo_baselines.load_old_repo_result(result_path)["fold"]
    fold_inputs = fold_arrays.load_fold_arrays(split_name, fold_index)
    with np.load(f"{ldascgb_runner.RUNS}/{split_name}_paper_f{fold_index}.npz") as ldascgb_fold_arrays:
        assert len(positive_class_probabilities_by_call) == len(fold_arrays.TEST_SET_NAMES)
        scores_by_set = {}
        for test_set_name, positive_class_probabilities in zip(fold_arrays.TEST_SET_NAMES,
                                                               positive_class_probabilities_by_call):
            paper_label = fold_arrays.PAPER_LABEL_BY_TEST_SET[test_set_name]
            old_repo_baselines.check_pairs_match_fold_inputs(fold_inputs, test_set_name,
                                                             ldascgb_fold_arrays[f"{paper_label}_pos"],
                                                             ldascgb_fold_arrays[f"{paper_label}_neg"])
            scores_by_set[test_set_name] = positive_class_probabilities
    old_repo_baselines.save_old_repo_fold_scores(
        METHOD_NAME, split_name, seed_index, fold_index, scores_by_set, fold_record,
        {"protocol": "paper", "n_estimators": fold_record["n_estimators"], "seconds": fold_record["seconds"],
         "svd_seed": compute_ldascgb_fold_seed(ldascgb_runner, seed_index, fold_index),
         "old_repo_result": os.path.relpath(result_path, old_repo_baselines.OLD_REPO_DIR)})


if __name__ == "__main__":
    split_name, seed_index = sys.argv[1], int(sys.argv[2])
    ldascgb_runner = old_repo_baselines.load_old_repo_script("run_ldascgb")
    old_repo_baselines.install_test_negative_scheme()
    old_repo_baselines.redirect_old_runner_outputs(ldascgb_runner, METHOD_NAME, ["LOGS", "RUNS"])
    old_repo_baselines.override_runner_setting(ldascgb_runner, "OLD_ENV", "ACIIDS_LDASCGB_PYTHON")
    if not ldascgb_runner.in_old_env():
        ldascgb_runner.build(split_name)
        sys.exit(subprocess.call([ldascgb_runner.OLD_ENV, os.path.abspath(__file__)] + sys.argv[1:]))
    positive_class_probabilities_by_call = []
    install_score_recorder(ldascgb_runner, positive_class_probabilities_by_call)
    fold_indices = [int(sys.argv[3])] if len(sys.argv) > 3 else range(fold_arrays.N_FOLDS)
    for fold_index in fold_indices:
        if not fold_arrays.is_fold_done(METHOD_NAME, split_name, seed_index, fold_index):
            run_ldascgb_fold_with_scores(ldascgb_runner, split_name, seed_index, fold_index,
                                         positive_class_probabilities_by_call)
