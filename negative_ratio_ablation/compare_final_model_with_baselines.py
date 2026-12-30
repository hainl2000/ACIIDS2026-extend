"""How a method of ours ranks against the nine baselines and the degree rule on the clean test-negative schemes (1:1 to
1:5, run_updated_dataset_experiments.py) of the six v2026 leaf splits, read from each scheme's summary.csv and
summary.md (summarize_ablation.py). Standard library only.

    python3 negative_ratio_ablation/compare_final_model_with_baselines.py [--method NAME] [--ratios 1,2,3,4,5]
        [--scheme-root-dir DIR]

Per ratio, one table for AUC and one for AUPR: a row per split and, per test set (U, D, H, MIX), the method's fold-mean
value, its rank among the method and the compared methods (#1 = best) and its margin over the best compared method.
Then how many (split, D / H / MIX) cells the method is first on, and every such cell where it is not, with the method
ahead of it. A split without the method's results is listed with the reason the summary gives (skipped for its
test-negative shortfall), or as not yet run; a compared method without results on a split is named.

--method: a score method name (default: the final model, method_registry.REFERENCE_METHOD_NAME), for example
cross_fitted_ldagm_hidden_dim_64 (the masked VGAE reference of before 2026-12-29).
--scheme-root-dir: the folder of the scheme folders (default cache/negative_ratio_ablation), for summaries copied
elsewhere, such as the cache/negative_ratio_ablation folder of a downloaded archive.
"""
import argparse
import csv
import os
import re
import sys

ABLATION_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ABLATION_DIR)
import method_registry  # noqa: E402
import run_updated_dataset_experiments  # noqa: E402
import scheme_layout  # noqa: E402
import summarize_ablation  # noqa: E402

SPLIT_LABEL_BY_NAME = {"dataset1_v2026_leaf": "Fu", "dataset2_v2026_leaf": "Zhou",
                       "lncrnadisease_benchmark_v2026_leaf": "LncRNADisease", "mndr_benchmark_v2026_leaf": "MNDR",
                       "hgcmlda_dataset1_v2026_leaf": "HGCMLDA-D1", "hgcmlda_dataset2_v2026_leaf": "HGCMLDA-D2"}
COMPARED_METHOD_NAMES = tuple(method_registry.METHODS[name].score_method_name
                              for name in run_updated_dataset_experiments.BASELINE_METHOD_NAMES) + (
    summarize_ablation.DEGREE_RULE_NAME,)
METRIC_NAMES = ("auc", "aupr")
HARD_TEST_SET_NAMES = ("test_degree_matched", "test_heuristic", "test_mixed")
SKIPPED_SPLIT_HEADER_PATTERN = re.compile(r"^## (\S+): skipped$")


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", default=method_registry.METHODS[method_registry.REFERENCE_METHOD_NAME]
                        .score_method_name, help="score method name to rank (default: the final model)")
    parser.add_argument("--ratios", default="1,2,3,4,5", help="comma-separated test-negative ratios")
    parser.add_argument("--scheme-root-dir", default=scheme_layout.SCHEME_ROOT_DIR,
                        help="folder of the scheme folders (default cache/negative_ratio_ablation)")
    return parser.parse_args()


def load_metric_values(summary_csv_path):
    """{(split name, score method name, test set name, metric name): fold-mean value} of a scheme's summary.csv."""
    metric_values = {}
    with open(summary_csv_path, newline="") as summary_file:
        for summary_row in csv.DictReader(summary_file):
            for metric_name in METRIC_NAMES:
                metric_values[(summary_row["split"], summary_row["method"], summary_row["test_set"],
                               metric_name)] = float(summary_row[f"{metric_name}_mean"])
    return metric_values


def load_skipped_split_notes(summary_markdown_path):
    """{split name: the summary.md sentence on why no method was run on it} of the scheme's skipped splits."""
    skipped_split_notes = {}
    if not os.path.exists(summary_markdown_path):
        return skipped_split_notes
    with open(summary_markdown_path) as summary_file:
        summary_lines = [line.rstrip("\n") for line in summary_file]
    for line_index, line in enumerate(summary_lines):
        header_match = SKIPPED_SPLIT_HEADER_PATTERN.match(line)
        if header_match:
            note_lines = [note_line for note_line in summary_lines[line_index + 1:line_index + 4] if note_line]
            skipped_split_notes[header_match.group(1)] = note_lines[0] if note_lines else "skipped"
    return skipped_split_notes


def compute_cell_rank(metric_values, split_name, method_name, test_set_name, metric_name):
    """(value of the method, its rank among the method and the compared methods with results, name of the best compared
    method, value of the best compared method) of one (split, test set, metric) cell."""
    method_value = metric_values[(split_name, method_name, test_set_name, metric_name)]
    compared_values = {compared_name: metric_values[(split_name, compared_name, test_set_name, metric_name)]
                       for compared_name in COMPARED_METHOD_NAMES
                       if (split_name, compared_name, test_set_name, metric_name) in metric_values}
    best_compared_name = max(compared_values, key=compared_values.get)
    rank = 1 + sum(compared_value > method_value for compared_value in compared_values.values())
    return method_value, rank, best_compared_name, compared_values[best_compared_name]


def run_comparison(arguments):
    test_negative_ratios = [int(ratio_text) for ratio_text in arguments.ratios.split(",")]
    print(f"{arguments.method} against {len(COMPARED_METHOD_NAMES) - 1} baselines and the degree rule; "
          "cell: value #rank margin over the best compared method")
    for test_negative_ratio in test_negative_ratios:
        scheme_name = run_updated_dataset_experiments.build_clean_scheme_name(test_negative_ratio)
        scheme_dir = os.path.join(arguments.scheme_root_dir, scheme_name)
        print(f"\n## 1:{test_negative_ratio} ({scheme_name})")
        summary_csv_path = os.path.join(scheme_dir, "summary.csv")
        if not os.path.exists(summary_csv_path):
            print(f"no summary.csv in {scheme_dir}")
            continue
        metric_values = load_metric_values(summary_csv_path)
        skipped_split_notes = load_skipped_split_notes(os.path.join(scheme_dir, "summary.md"))
        ranked_split_names = [split_name for split_name in SPLIT_LABEL_BY_NAME
                              if (split_name, arguments.method, "test_mixed", "auc") in metric_values]
        for split_name in SPLIT_LABEL_BY_NAME:
            if split_name not in ranked_split_names:
                print(f"{SPLIT_LABEL_BY_NAME[split_name]}: " +
                      skipped_split_notes.get(split_name, f"no results of {arguments.method} yet"))
        for split_name in ranked_split_names:
            missing_compared_names = [compared_name for compared_name in COMPARED_METHOD_NAMES
                                      if (split_name, compared_name, "test_mixed", "auc") not in metric_values]
            if missing_compared_names:
                print(f"{SPLIT_LABEL_BY_NAME[split_name]}: no results of {', '.join(missing_compared_names)}")
        if not ranked_split_names:
            continue
        not_first_lines = []
        for metric_name in METRIC_NAMES:
            print(f"\n{metric_name.upper():<14}" + "".join(
                f"{summarize_ablation.PAPER_LABEL_BY_TEST_SET[test_set_name]:<24}"
                for test_set_name in summarize_ablation.TEST_SET_NAMES))
            n_first_cells = 0
            for split_name in ranked_split_names:
                cell_texts = []
                for test_set_name in summarize_ablation.TEST_SET_NAMES:
                    method_value, rank, best_compared_name, best_compared_value = compute_cell_rank(
                        metric_values, split_name, arguments.method, test_set_name, metric_name)
                    cell_texts.append(f"{method_value:.4f} #{rank} {method_value - best_compared_value:+.4f}")
                    if test_set_name in HARD_TEST_SET_NAMES:
                        n_first_cells += rank == 1
                        if rank > 1:
                            not_first_lines.append(
                                f"  {metric_name.upper()} {SPLIT_LABEL_BY_NAME[split_name]} "
                                f"{summarize_ablation.PAPER_LABEL_BY_TEST_SET[test_set_name]}: {method_value:.4f}, "
                                f"rank {rank}, behind {best_compared_name} {best_compared_value:.4f}")
                print(f"{SPLIT_LABEL_BY_NAME[split_name]:<14}" + "".join(f"{text:<24}" for text in cell_texts))
            print(f"first on {n_first_cells} of {len(ranked_split_names) * len(HARD_TEST_SET_NAMES)} D / H / MIX "
                  "cells")
        print("not first on D / H / MIX:" + ("\n" + "\n".join(not_first_lines) if not_first_lines else " none"))


if __name__ == "__main__":
    run_comparison(parse_arguments())
