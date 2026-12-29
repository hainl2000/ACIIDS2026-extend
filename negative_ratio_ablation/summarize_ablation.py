"""Tables of a test-negative scheme: fold-mean test AUC / AUPR of every method, split and test set, next to the degree
rule (project environment).

    python negative_ratio_ablation/summarize_ablation.py <scheme name>
      -> cache/negative_ratio_ablation/<scheme>/summary.csv   one row per (split, method, test set): n seeds, AUC and
                                                               AUPR mean and sd over the seeds of the 5-fold mean
         cache/negative_ratio_ablation/<scheme>/summary.md    AUC and AUPR tables per split, and the test sets' sizes

A method counts with its seeds whose five folds are all saved (results/<method>/*.json, written with the scores by
published_baselines/fold_arrays.save_fold_scores). The degree rule (log1p lncRNA degree + log1p disease degree in the
fold's training graph) is computed from the scheme's fold inputs, so it is scored on the same pairs.
"""
import glob
import json
import os
import sys
from collections import defaultdict

ABLATION_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ABLATION_DIR)
import method_registry  # noqa: E402
import scheme_layout  # noqa: E402

N_FOLDS = 5
TEST_SET_NAMES = ("test_uniform", "test_degree_matched", "test_heuristic", "test_mixed")
PAPER_LABEL_BY_TEST_SET = {"test_uniform": "U", "test_degree_matched": "D", "test_heuristic": "H", "test_mixed": "MIX"}
DEGREE_RULE_NAME = "degree_rule"


def compute_degree_rule_rows(scheme_name, split_name):
    import numpy as np
    from sklearn.metrics import auc, precision_recall_curve, roc_auc_score
    metric_values = defaultdict(list)
    for fold_number in range(1, N_FOLDS + 1):
        fold_input_path = os.path.join(scheme_layout.build_fold_input_dir(scheme_name),
                                       f"{split_name}_fold{fold_number}.npz")
        if not os.path.exists(fold_input_path):
            return []
        with np.load(fold_input_path) as fold_inputs:
            training_adjacency = fold_inputs["training_lncrna_disease_adjacency"]
            n_lncrnas = int(fold_inputs["n_lncrnas"])
            log_lncrna_degrees = np.log1p(training_adjacency.sum(1))
            log_disease_degrees = np.log1p(training_adjacency.sum(0))
            for test_set_name in TEST_SET_NAMES:
                pairs, labels = fold_inputs[f"{test_set_name}_pairs"], fold_inputs[f"{test_set_name}_labels"]
                scores = log_lncrna_degrees[pairs[:, 0]] + log_disease_degrees[pairs[:, 1] - n_lncrnas]
                precisions, recalls, _ = precision_recall_curve(labels, scores)
                metric_values[("auc", test_set_name)].append(roc_auc_score(labels, scores))
                metric_values[("aupr", test_set_name)].append(auc(recalls, precisions))
    return [{"split": split_name, "method": DEGREE_RULE_NAME, "test_set": test_set_name,
             "paper_label": PAPER_LABEL_BY_TEST_SET[test_set_name], "n_seeds": 1,
             "auc_mean": float(np.mean(metric_values[("auc", test_set_name)])), "auc_sd": 0.0,
             "aupr_mean": float(np.mean(metric_values[("aupr", test_set_name)])), "aupr_sd": 0.0}
            for test_set_name in TEST_SET_NAMES]


def compute_method_rows(scheme_name, split_name, score_method_name):
    import numpy as np
    fold_records_by_seed = defaultdict(dict)
    for record_path in glob.glob(os.path.join(scheme_layout.build_result_dir(scheme_name), score_method_name,
                                              f"{score_method_name}_{split_name}_seed*_fold*.json")):
        with open(record_path) as record_file:
            fold_record = json.load(record_file)
        fold_records_by_seed[fold_record["seed"]][fold_record["fold"]] = fold_record
    complete_seeds = sorted(seed for seed, fold_records in fold_records_by_seed.items()
                            if len(fold_records) == N_FOLDS)
    method_rows = []
    for test_set_name in TEST_SET_NAMES if complete_seeds else ():
        seed_means = {metric_name: [np.mean([record[f"{metric_name}_{test_set_name}"]
                                             for record in fold_records_by_seed[seed].values()])
                                    for seed in complete_seeds] for metric_name in ("auc", "aupr")}
        method_rows.append({"split": split_name, "method": score_method_name, "test_set": test_set_name,
                            "paper_label": PAPER_LABEL_BY_TEST_SET[test_set_name], "n_seeds": len(complete_seeds),
                            "auc_mean": float(np.mean(seed_means["auc"])), "auc_sd": float(np.std(seed_means["auc"])),
                            "aupr_mean": float(np.mean(seed_means["aupr"])),
                            "aupr_sd": float(np.std(seed_means["aupr"]))})
    return method_rows


def format_metric_table(summary_frame, split_name, metric_name):
    split_frame = summary_frame[summary_frame["split"] == split_name]
    method_order = [DEGREE_RULE_NAME] + [method_registry.METHODS[name].score_method_name
                                         for name in method_registry.DEFAULT_METHOD_ORDER]
    # the other saved methods (our size and component variants, such as the reference cross_fitted_ldagm_hidden_dim_64)
    method_order += sorted(set(split_frame["method"]) - set(method_order))
    table_lines = [f"| method | seeds | " + " | ".join(PAPER_LABEL_BY_TEST_SET[name] for name in TEST_SET_NAMES) + " |",
                   "|---|---|" + "---|" * len(TEST_SET_NAMES)]
    for method_name in [name for name in method_order if name in set(split_frame["method"])]:
        method_frame = split_frame[split_frame["method"] == method_name].set_index("test_set")
        table_lines.append(f"| {method_name} | {int(method_frame['n_seeds'].iloc[0])} | " + " | ".join(
            f"{method_frame.loc[name, f'{metric_name}_mean']:.4f}" for name in TEST_SET_NAMES) + " |")
    return "\n".join(table_lines)


def summarize_scheme(scheme_name):
    import pandas as pd
    summary_rows = []
    split_names = [split_name for split_name in scheme_layout.ALL_SPLIT_NAMES if os.path.exists(os.path.join(
        scheme_layout.build_fold_input_dir(scheme_name), f"{split_name}_fold1.npz"))]
    for split_name in split_names:
        summary_rows += compute_degree_rule_rows(scheme_name, split_name)
        for method in method_registry.METHODS.values():
            summary_rows += compute_method_rows(scheme_name, split_name, method.score_method_name)
    summary_frame = pd.DataFrame(summary_rows)
    scheme_dir = scheme_layout.build_scheme_dir(scheme_name)
    summary_frame.to_csv(os.path.join(scheme_dir, "summary.csv"), index=False)
    markdown_parts = [f"# {scheme_name}: test AUC / AUPR, fold mean (mean over the seeds with 5 folds saved)\n"]
    for split_name in split_names:
        report_path = os.path.join(scheme_layout.build_test_negative_dir(scheme_name), f"{split_name}_report.json")
        if os.path.exists(report_path):
            with open(report_path) as report_file:
                split_report = json.load(report_file)
            first_fold = split_report["folds"][0]
            repeated = sum(sum(fold_report["repeated_pairs_by_set"].values()) for fold_report in split_report["folds"])
            markdown_parts.append(f"## {split_name}\n\nfold 1: {first_fold['n_test_positives']} test positives; "
                                  f"negatives " + ", ".join(f"{PAPER_LABEL_BY_TEST_SET[name]} {count}" for name, count
                                                            in first_fold["n_negatives_by_set"].items()) +
                                  f"; repeated negative pairs over the 5 folds and 4 sets: {repeated}; largest "
                                  f"shortfall of a fold's test set: "
                                  f"{split_report.get('max_fold_shortfall_rate', 0.0):.2%}\n")
        else:
            markdown_parts.append(f"## {split_name}\n")
        markdown_parts.append("AUC\n\n" + format_metric_table(summary_frame, split_name, "auc") + "\n")
        markdown_parts.append("AUPR\n\n" + format_metric_table(summary_frame, split_name, "aupr") + "\n")
    for split_name in scheme_layout.ALL_SPLIT_NAMES:
        split_report = scheme_layout.load_test_negative_report(scheme_name, split_name)
        if split_report is not None and split_report.get("is_skipped"):
            markdown_parts.append(f"## {split_name}: skipped\n\nA fold's test set lacks "
                                  f"{split_report['max_fold_shortfall_rate']:.2%} of its negatives, more than the "
                                  f"{split_report['max_shortfall_rate']:.2%} allowed (test_negative_schemes.py "
                                  f"--max-shortfall-rate): no method was run on it.\n")
    with open(os.path.join(scheme_dir, "summary.md"), "w") as markdown_file:
        markdown_file.write("\n".join(markdown_parts))
    print(f"{scheme_name}: summary of {len(split_names)} splits -> {scheme_dir}/summary.md", flush=True)


if __name__ == "__main__":
    summarize_scheme(sys.argv[1])
