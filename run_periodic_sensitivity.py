"""Sensitivity of the periodic score encoding to sigma, k and d, on a linear-encoding base variant with node embeddings.

The base variant is run with periodic encoding at fixed settings: config.PERIODIC_SENSITIVITY_BASE_SETTINGS, and one
setting varied at a time over config.PERIODIC_SENSITIVITY_*. For every setting and fold: the validation AUC on the
hold-out of run_cross_validation.build_validation_holdout (network fitted on the other training pairs) and the test
logits (network fitted on every training pair). The results are reported, never used to choose a setting.

    python run_periodic_sensitivity.py <base variant tag> <split name> <seed index> <fold number>
    python run_periodic_sensitivity.py summary <base variant tag> [seed index, default 0]

Results: CACHE_DIR/periodic_sensitivity/cross_fitted_ldagm_<base>_periodic_frequency_init_std<sigma>_n_frequencies<k>_
embedding_dim<d>_<split>_seed<k>_fold<k>.npz; summary: LOG_DIR/cross_fitted_ldagm/periodic_sensitivity_<base>.csv.
"""
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
REPO_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO_DIR)
os.chdir(REPO_DIR)

import dataclasses

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import config
import dataset_files
import run_cross_validation
from periodic_feature_embedding import PeriodicEncodingSettings


def build_sensitivity_settings():
    """[PeriodicEncodingSettings]: the base, then one setting varied at a time (each setting once)."""
    base_settings = PeriodicEncodingSettings(*config.PERIODIC_SENSITIVITY_BASE_SETTINGS)
    sensitivity_settings = []
    for setting_name, values in (("frequency_init_std", config.PERIODIC_SENSITIVITY_FREQUENCY_INIT_STDS),
                                 ("n_frequencies", config.PERIODIC_SENSITIVITY_N_FREQUENCIES),
                                 ("embedding_dim", config.PERIODIC_SENSITIVITY_EMBEDDING_DIMS)):
        for value in values:
            settings = dataclasses.replace(base_settings, **{setting_name: value})
            if settings not in sensitivity_settings:
                sensitivity_settings.append(settings)
    return sensitivity_settings


def build_sensitivity_result_path(base_variant_tag, settings, split_name, seed_index, fold_index):
    return (f"{config.CACHE_DIR}/periodic_sensitivity/{run_cross_validation.MODEL_NAME}_{base_variant_tag}_periodic_"
            f"frequency_init_std{settings.frequency_init_std:g}_n_frequencies{settings.n_frequencies}_"
            f"embedding_dim{settings.embedding_dim}_{split_name}_seed{seed_index}_fold{fold_index + 1}"
            f"{run_cross_validation.build_device_suffix(base_variant_tag)}.npz")


def run_sensitivity_fold(base_variant_tag, split_name, fold_index, seed_index):
    """Every sensitivity setting on one fold; the fold's inputs and validation hold-out are built once."""
    base_variant = config.VARIANTS_BY_TAG[base_variant_tag]
    assert base_variant.feature_encoding == "linear" and base_variant.use_node_embeddings
    periodic_variant = dataclasses.replace(base_variant, feature_encoding="periodic")
    pending_settings = [settings for settings in build_sensitivity_settings() if not os.path.exists(
        build_sensitivity_result_path(base_variant_tag, settings, split_name, seed_index, fold_index))]
    if not pending_settings:
        return
    split_context = run_cross_validation.build_split_context(split_name)
    fold_inputs = run_cross_validation.build_fold_inputs(periodic_variant, split_name, fold_index, seed_index,
                                                         split_context)
    validation_holdout = run_cross_validation.build_validation_holdout(fold_inputs, fold_index, seed_index)
    for settings in pending_settings:
        start_time = time.time()
        sensitivity_result = {
            "periodic_settings": np.array(dataclasses.astuple(settings), dtype=float),
            "holdout_validation_auc": run_cross_validation.compute_holdout_validation_auc(
                periodic_variant, fold_inputs, validation_holdout, settings, fold_index, seed_index)}
        test_logits_by_set = run_cross_validation.predict_test_logits_by_set(periodic_variant, fold_inputs, settings,
                                                                             fold_index, seed_index)
        for set_name in fold_inputs.test_set_names:
            sensitivity_result[f"{set_name}_labels"] = fold_inputs.labels_by_set[set_name]
            sensitivity_result[f"{set_name}_logits"] = test_logits_by_set[set_name]
        sensitivity_result["runtime_seconds"] = round(time.time() - start_time)
        run_cross_validation._save_npz(
            build_sensitivity_result_path(base_variant_tag, settings, split_name, seed_index, fold_index),
            sensitivity_result)
        print(f"  [{split_name}] fold {fold_index + 1} sigma {settings.frequency_init_std:g} k {settings.n_frequencies}"
              f" d {settings.embedding_dim}: validation AUC {sensitivity_result['holdout_validation_auc']:.4f} | "
              f"{sensitivity_result['runtime_seconds']}s", flush=True)


def build_sensitivity_summary(base_variant_tag, seed_index):
    """DataFrame, one row per (split, settings, evaluation set) whose folds are all done: fold-mean AUC (and AUPR for
    the test sets); evaluation set "validation" = the hold-out."""
    summary_rows = []
    for split_name in config.SPLITS:
        n_folds = dataset_files.load_n_folds(split_name)
        for settings in build_sensitivity_settings():
            result_paths = [build_sensitivity_result_path(base_variant_tag, settings, split_name, seed_index,
                                                          fold_index) for fold_index in range(n_folds)]
            if not all(map(os.path.exists, result_paths)):
                continue
            sensitivity_results = [np.load(path) for path in result_paths]
            settings_columns = {"split": split_name, **dataclasses.asdict(settings), "n_folds": n_folds}
            summary_rows.append({**settings_columns, "evaluation_set": "validation", "paper_label": "VAL",
                                 "auc_mean": np.mean([result["holdout_validation_auc"]
                                                      for result in sensitivity_results])})
            for set_name in config.TEST_SET_NAMES:
                if f"{set_name}_labels" not in sensitivity_results[0]:
                    continue
                summary_rows.append({
                    **settings_columns, "evaluation_set": set_name,
                    "paper_label": config.PAPER_LABEL_BY_TEST_SET[set_name],
                    "auc_mean": np.mean([roc_auc_score(result[f"{set_name}_labels"], result[f"{set_name}_logits"])
                                         for result in sensitivity_results]),
                    "aupr_mean": np.mean([average_precision_score(result[f"{set_name}_labels"],
                                                                  result[f"{set_name}_logits"])
                                          for result in sensitivity_results])})
    return pd.DataFrame(summary_rows)


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        base_variant_tag = sys.argv[2]
        sensitivity_summary = build_sensitivity_summary(base_variant_tag, int(sys.argv[3]) if len(sys.argv) > 3 else 0)
        summary_path = f"{config.LOG_DIR}/cross_fitted_ldagm/periodic_sensitivity_{base_variant_tag}.csv"
        sensitivity_summary.to_csv(summary_path, index=False)
        print(sensitivity_summary.pivot_table(index=["split", "frequency_init_std", "n_frequencies", "embedding_dim"],
                                              columns="paper_label", values="auc_mean").round(4).to_string())
    else:
        run_sensitivity_fold(sys.argv[1], sys.argv[2], int(sys.argv[4]) - 1, int(sys.argv[3]))
