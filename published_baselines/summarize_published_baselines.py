"""Fold-mean test AUC / AUPR of the published baselines next to the degree rule and our model, per leaf split.

    python published_baselines/summarize_published_baselines.py [split ...]   (default: fold_arrays.BASELINE_SPLITS)
      -> logs/published_baselines/summary_<split>.csv   one row per (model, test set)
         logs/published_baselines/summary.md            AUC tables (mean +- sd over seeds) of the chosen splits

The baselines of the old repo (HGC-GAN, MMHGAN, LDA-SCGB, original LDAGM: ../ACIIDS2026/experiments/run_*.py, run on the
same folds and test pairs, checked for the published splits) are read from their result files in OLD_REPO_LOG_DIR,
under the protocols of OLD_REPO_BASELINES.

A baseline counts with the seeds whose five folds are all done (cache/published_baselines/<method>/*.json); mean and
sd are over those seeds of the 5-fold mean. The degree rule (log1p lncRNA degree + log1p disease degree in the fold's
training graph) is computed from the fold inputs. Our model's rows are read from logs/cross_fitted_ldagm/
summary_<split>.csv (seed 0) for OUR_MODEL_VARIANTS; all rows are scored on the same test pairs.
"""
import glob
import json
import os
import sys
from collections import defaultdict

REPOSITORY_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPOSITORY_ROOT)

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import fold_arrays

SUMMARY_DIR = "./logs/published_baselines"
BASELINE_LABEL_BY_METHOD = {"hgcmlda": "HGCMLDA", "vghb": "LDA-VGHB", "garb": "LDA-GARB", "gchirflda": "GCHIRFLDA",
                            "mvigcn": "MVIGCN (our implementation)"}
OLD_REPO_LOG_DIR = os.environ.get("ACIIDS_OLD_REPO_LOG_DIR", "../ACIIDS2026/logs")
OLD_REPO_BASELINES = (   # (log folder, protocol, label); compare_models.py of the old repo. HGC-GAN's "val"
                         # protocol (epoch chosen on validation) is left out, at the user's request (2026-12-17)
    ("hgcgan", "paper", "HGC-GAN (paper protocol: epoch chosen on test U, as its code)"),
    ("mmhgan", "paper", "MMHGAN"),
    ("glalda", "paper", "GLALDA (paper protocol: epoch chosen on test U, as its code)"),
    ("ldascgb", "paper", "LDA-SCGB"),
    ("ldagm_original", "noval", "LDAGM (original)"))
OUR_MODEL_VARIANTS = {
    "five_features_with_embeddings_test_reads_chunk_graph_mean_without_mirna_scores": "ours: mu + 3 scores, LDAGM",
    "three_features_with_embeddings_test_reads_chunk_graph_mean_random_forest": "ours: mu + 3 scores, random forest",
    "three_features_with_embeddings_test_reads_chunk_graph_mean_lightgbm": "ours: mu + 3 scores, LightGBM",
    "three_features_with_embeddings_test_reads_chunk_graph_mean_xgboost": "ours: mu + 3 scores, XGBoost"}


def compute_degree_rule_rows(split_name):
    """Rows of the degree rule (no learning)."""
    metric_values = defaultdict(list)
    for fold_index in range(fold_arrays.N_FOLDS):
        fold_arrays_of_fold = fold_arrays.load_fold_arrays(split_name, fold_index)
        training_adjacency = fold_arrays_of_fold["training_lncrna_disease_adjacency"]
        log_lncrna_degrees, log_disease_degrees = np.log1p(training_adjacency.sum(1)), np.log1p(training_adjacency.sum(0))
        for test_set_name in fold_arrays.TEST_SET_NAMES:
            lncrna_indices, disease_indices = fold_arrays.convert_pairs_to_indices(
                fold_arrays_of_fold[f"{test_set_name}_pairs"], fold_arrays_of_fold["n_lncrnas"])
            scores = log_lncrna_degrees[lncrna_indices] + log_disease_degrees[disease_indices]
            labels = fold_arrays_of_fold[f"{test_set_name}_labels"]
            metric_values[("auc", test_set_name)].append(roc_auc_score(labels, scores))
            metric_values[("aupr", test_set_name)].append(fold_arrays.compute_aupr(labels, scores))
    return [{"split": split_name, "model": "degree rule", "protocol": "none (no learning)", "test_set": test_set_name,
             "paper_label": fold_arrays.PAPER_LABEL_BY_TEST_SET[test_set_name], "n_seeds": 1,
             "auc_mean": float(np.mean(metric_values[("auc", test_set_name)])), "auc_sd": 0.0,
             "aupr_mean": float(np.mean(metric_values[("aupr", test_set_name)])), "aupr_sd": 0.0}
            for test_set_name in fold_arrays.TEST_SET_NAMES]


def compute_baseline_rows(split_name, method_name):
    """Rows of one baseline over its complete seeds (none when no seed is complete)."""
    fold_records_by_seed = defaultdict(dict)
    for record_path in glob.glob(f"{fold_arrays.RESULT_CACHE_DIR}/{method_name}/{method_name}_{split_name}_seed*_fold*.json"):
        with open(record_path) as record_file:
            fold_record = json.load(record_file)
        fold_records_by_seed[fold_record["seed"]][fold_record["fold"]] = fold_record
    complete_seeds = sorted(seed for seed, records in fold_records_by_seed.items() if len(records) == fold_arrays.N_FOLDS)
    if not complete_seeds:
        return []
    protocol = next(iter(fold_records_by_seed[complete_seeds[0]].values()))["protocol"]
    baseline_rows = []
    for test_set_name in fold_arrays.TEST_SET_NAMES:
        fold_means = {metric_name: [np.mean([record[f"{metric_name}_{test_set_name}"]
                                             for record in fold_records_by_seed[seed].values()])
                                    for seed in complete_seeds] for metric_name in ("auc", "aupr")}
        baseline_rows.append({"split": split_name, "model": BASELINE_LABEL_BY_METHOD[method_name], "protocol": protocol,
                              "test_set": test_set_name, "paper_label": fold_arrays.PAPER_LABEL_BY_TEST_SET[test_set_name],
                              "n_seeds": len(complete_seeds),
                              "auc_mean": float(np.mean(fold_means["auc"])), "auc_sd": float(np.std(fold_means["auc"])),
                              "aupr_mean": float(np.mean(fold_means["aupr"])),
                              "aupr_sd": float(np.std(fold_means["aupr"]))})
    return baseline_rows


def compute_old_repo_baseline_rows(split_name, log_folder_name, protocol, model_label):
    """Rows of one old-repo baseline over its complete seeds: one file per 5-fold run (HGC-GAN, list "folds") or one
    file per fold (key "fold"), test sets keyed U / D / H / MIX with auc and aupr."""
    fold_metrics_by_seed = defaultdict(dict)
    for record_path in glob.glob(f"{OLD_REPO_LOG_DIR}/{log_folder_name}/{split_name}_{protocol}_s*.json"):
        with open(record_path) as record_file:
            run_record = json.load(record_file)
        for fold_record in run_record["folds"] if "folds" in run_record else [run_record["fold"]]:
            fold_metrics_by_seed[run_record["seed"]][fold_record["fold"]] = fold_record
    complete_seeds = sorted(seed for seed, fold_records in fold_metrics_by_seed.items()
                            if len(fold_records) == fold_arrays.N_FOLDS)
    old_baseline_rows = []
    for test_set_name in fold_arrays.TEST_SET_NAMES if complete_seeds else ():
        paper_label = fold_arrays.PAPER_LABEL_BY_TEST_SET[test_set_name]
        fold_means = {metric_name: [np.mean([fold_record[paper_label][metric_name]
                                             for fold_record in fold_metrics_by_seed[seed].values()])
                                    for seed in complete_seeds] for metric_name in ("auc", "aupr")}
        old_baseline_rows.append({"split": split_name, "model": model_label, "protocol": f"old repo, {protocol}",
                                  "test_set": test_set_name, "paper_label": paper_label, "n_seeds": len(complete_seeds),
                                  "auc_mean": float(np.mean(fold_means["auc"])), "auc_sd": float(np.std(fold_means["auc"])),
                                  "aupr_mean": float(np.mean(fold_means["aupr"])),
                                  "aupr_sd": float(np.std(fold_means["aupr"]))})
    return old_baseline_rows


def load_our_model_rows(split_name):
    summary_path = f"./logs/cross_fitted_ldagm/summary_{split_name}.csv"
    if not os.path.exists(summary_path):
        return []
    summary_frame = pd.read_csv(summary_path)
    our_rows = []
    for variant_tag, model_label in OUR_MODEL_VARIANTS.items():
        variant_frame = summary_frame[(summary_frame["variant"] == variant_tag) & (summary_frame["seed_index"] == 0)]
        for _, variant_row in variant_frame.iterrows():
            our_rows.append({"split": split_name, "model": model_label, "protocol": "ours (seed 0)",
                             "test_set": variant_row["test_set"], "paper_label": variant_row["paper_label"],
                             "n_seeds": 1, "auc_mean": float(variant_row["auc_mean"]), "auc_sd": float("nan"),
                             "aupr_mean": float(variant_row["aupr_mean"]), "aupr_sd": float("nan")})
    return our_rows


def format_auc_table(summary_frame, metric_name):
    """Markdown table: one row per model, one column per test set, 'mean +- sd (n seeds)'."""
    table_lines = ["| model | seeds | " + " | ".join(fold_arrays.PAPER_LABEL_BY_TEST_SET[name]
                                                   for name in fold_arrays.TEST_SET_NAMES) + " |",
                   "|---|---|" + "---|" * len(fold_arrays.TEST_SET_NAMES)]
    for model_label in dict.fromkeys(summary_frame["model"]):
        model_frame = summary_frame[summary_frame["model"] == model_label].set_index("test_set")
        cells = []
        for test_set_name in fold_arrays.TEST_SET_NAMES:
            mean_value, sd_value = model_frame.loc[test_set_name, f"{metric_name}_mean"], \
                model_frame.loc[test_set_name, f"{metric_name}_sd"]
            cells.append(f"{mean_value:.4f}" + ("" if np.isnan(sd_value) or model_frame["n_seeds"].iloc[0] < 2
                                               else f" ± {sd_value:.4f}"))
        table_lines.append(f"| {model_label} | {model_frame['n_seeds'].iloc[0]} | " + " | ".join(cells) + " |")
    return "\n".join(table_lines)


def run_summary(split_names):
    os.makedirs(SUMMARY_DIR, exist_ok=True)
    markdown_sections = []
    for split_name in split_names:
        summary_rows = compute_degree_rule_rows(split_name)
        for method_name in BASELINE_LABEL_BY_METHOD:
            summary_rows += compute_baseline_rows(split_name, method_name)
        for log_folder_name, protocol, model_label in OLD_REPO_BASELINES:
            summary_rows += compute_old_repo_baseline_rows(split_name, log_folder_name, protocol, model_label)
        summary_rows += load_our_model_rows(split_name)
        summary_frame = pd.DataFrame(summary_rows)
        summary_frame.to_csv(f"{SUMMARY_DIR}/summary_{split_name}.csv", index=False)
        markdown_sections += [f"## {split_name}: test AUC", format_auc_table(summary_frame, "auc"),
                              f"## {split_name}: test AUPR", format_auc_table(summary_frame, "aupr")]
    markdown_text = "\n\n".join(markdown_sections) + "\n"
    summary_markdown_name = ("summary.md" if list(split_names) == list(fold_arrays.BASELINE_SPLITS)
                             else f"summary_{'_and_'.join(split_names)}.md")
    with open(f"{SUMMARY_DIR}/{summary_markdown_name}", "w") as markdown_file:
        markdown_file.write(markdown_text)
    print(markdown_text)


if __name__ == "__main__":
    run_summary([argument for argument in sys.argv[1:] if not argument.startswith("--")] or fold_arrays.BASELINE_SPLITS)
