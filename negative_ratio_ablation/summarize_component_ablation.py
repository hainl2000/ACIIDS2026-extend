"""Tables of the component ablation of our model (run_component_ablation.py) on a scheme (project environment).

    python negative_ratio_ablation/summarize_component_ablation.py <scheme name>
      -> cache/negative_ratio_ablation/<scheme>/component_ablation_summary.csv   one row per (group, variant, split, test
             set): n seeds, AUC and AUPR mean and sd over the seeds of the 5-fold mean, validation AUC
         cache/negative_ratio_ablation/<scheme>/component_ablation_paired_differences.csv   one row per (group, variant,
             metric): the variant's differences from the reference model on the same (split, seed, fold), pooled over the
             group's complete splits: number of folds, mean difference, folds where the variant is better, Wilcoxon p
         cache/negative_ratio_ablation/<scheme>/component_ablation_summary.md   per group: the mean over the splits where
             every variant of the group is saved, with the paired differences of AUC MIX and AUC D, then each split

A variant counts with its seeds whose five folds are all saved (summarize_ablation.compute_method_rows). The validation
AUC is the best epoch's AUC of early stopping on the validation hold-out of the training pairs
(early_stopping_validation_auc_by_epoch of the run's own result file in results/<method>_runs/), averaged over the
saved folds; it never reads the test pairs, so a setting of the sensitivity groups can be chosen on it.
"""
import glob
import json
import os
import sys

ABLATION_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ABLATION_DIR)
import method_registry  # noqa: E402
import scheme_layout  # noqa: E402
import summarize_ablation  # noqa: E402

TEST_SET_NAMES = summarize_ablation.TEST_SET_NAMES
PAPER_LABEL_BY_TEST_SET = summarize_ablation.PAPER_LABEL_BY_TEST_SET
REFERENCE_LABEL = "reference"
PAIRED_METRIC_KEYS = ("auc_test_mixed", "auc_test_degree_matched", "auc_test_heuristic", "auc_test_uniform",
                      "aupr_test_mixed")
DESCRIPTION_BY_GROUP = {
    "cross_fitting": "the cross-fitting and the test pairs' node embeddings (reference: cross-fitted, test pairs read "
                     "the chunk-graph mean)",
    "chunking_scenarios": "the chunking scenarios and their weights (reference: pair, row, family and leaf, weighted "
                          "from rho and s)",
    "pair_features": "the pair features (reference: masked-GAE node embeddings + kronrls_gip_score, "
                     "log_three_path_count, mean_semantic_similarity)",
    "number_of_chunks": "chunks per chunking scenario (reference: 4)",
    "mask_edge_rate": "share of the association edges the masked GAE hides every epoch (reference: 50%)",
    "mask_row_rate": "share of the lncRNAs whose lncRNA-disease row the masked GAE hides every epoch (reference: 10%)",
    "input_masking": "the masked GAE's input masking (reference: 50% of the association edges and the lncRNA-disease "
                     "rows of 10% of the lncRNAs hidden every epoch)",
    "embedding_encoder": "encoder of the masked GAE (reference: an MLP on the rows of the heterogeneous adjacency)",
    "training_negatives": "training negatives of the pair classifier (reference: uniform and degree-matched, 1:2)",
    "node_embedding_objective": "node-embedding objective (reference: masked GAE, no KL term)",
    "ldagm_width": "LDAGM width, the size both branches are projected to and summed into (reference: 64)",
    "node_embedding_size": "output size of the masked GAE (reference: 128)",
}


def build_variant_method_name(variant_label):
    if variant_label == REFERENCE_LABEL:
        return method_registry.REFERENCE_METHOD_NAME
    return method_registry.build_component_ablation_method_name(variant_label)


def load_fold_records(scheme_name, split_name, method_name):
    """{(seed, fold number): the fold's score record (json: AUC and AUPR of each test set)} of the method's saved
    folds of the split."""
    fold_records_by_key = {}
    for record_path in glob.glob(os.path.join(scheme_layout.build_result_dir(scheme_name), method_name,
                                              f"{method_name}_{split_name}_seed*_fold*.json")):
        with open(record_path) as record_file:
            fold_record = json.load(record_file)
        fold_records_by_key[(fold_record["seed"], fold_record["fold"])] = fold_record
    return fold_records_by_key


def load_validation_aucs(scheme_name, split_name, method_name):
    """{(seed, fold number): best validation AUC of early stopping} of the method's run files of the split
    (results/<method>_runs/, named by run_our_model.py)."""
    import numpy as np
    variant_tag = method_registry.OUR_MODEL_VARIANT_TAG_BY_METHOD[method_name]
    run_dir = os.path.join(scheme_layout.build_result_dir(scheme_name), f"{method_name}_runs")
    validation_auc_by_key = {}
    for (seed_index, fold_number) in load_fold_records(scheme_name, split_name, method_name):
        run_paths = [path for path in glob.glob(os.path.join(
            run_dir, f"cross_fitted_ldagm_{variant_tag}_{split_name}_seed{seed_index}_fold{fold_number}*.npz"))
            if ".partial." not in path]
        if len(run_paths) != 1:
            continue
        with np.load(run_paths[0]) as run_result:
            if "early_stopping_validation_auc_by_epoch" in run_result:
                validation_auc_by_key[(seed_index, fold_number)] = float(
                    run_result["early_stopping_validation_auc_by_epoch"].max())
    return validation_auc_by_key


def build_summary_rows(scheme_name, split_names):
    import numpy as np
    summary_rows = []
    for group_name, suffixes in method_registry.COMPONENT_ABLATION_SUFFIXES_BY_GROUP.items():
        for variant_label in (REFERENCE_LABEL,) + suffixes:
            method_name = build_variant_method_name(variant_label)
            for split_name in split_names:
                validation_aucs = list(load_validation_aucs(scheme_name, split_name, method_name).values())
                for method_row in summarize_ablation.compute_method_rows(scheme_name, split_name, method_name):
                    summary_rows.append({"group": group_name, "variant": variant_label, **method_row,
                                         "validation_auc_mean": float(np.mean(validation_aucs)) if validation_aucs
                                         else float("nan"), "n_validation_folds": len(validation_aucs)})
    return summary_rows


def find_complete_splits(summary_frame, group_name, split_names):
    """The splits where the reference model and every variant of the group are saved."""
    group_frame = summary_frame[summary_frame["group"] == group_name]
    variant_labels = {REFERENCE_LABEL} | set(method_registry.COMPONENT_ABLATION_SUFFIXES_BY_GROUP[group_name])
    return [split_name for split_name in split_names
            if set(group_frame[group_frame["split"] == split_name]["variant"]) >= variant_labels]


def compute_paired_differences(scheme_name, split_names, method_name, metric_key):
    """(n_folds,) differences variant - reference of a fold metric (a key of the score records, such as
    auc_test_mixed) on the (split, seed, fold) both saved, pooled over split_names."""
    import numpy as np
    differences = []
    for split_name in split_names:
        reference_records = load_fold_records(scheme_name, split_name, method_registry.REFERENCE_METHOD_NAME)
        variant_records = load_fold_records(scheme_name, split_name, method_name)
        differences += [variant_records[key][metric_key] - reference_records[key][metric_key]
                        for key in sorted(set(reference_records) & set(variant_records))]
    return np.array(differences)


def summarize_paired_differences(differences):
    """{n_folds, mean_difference, n_better, wilcoxon_significance_probability} of paired differences; the
    significance probability (p-value) of the Wilcoxon signed-rank test is 1 when every difference is 0 and NaN when
    there are none."""
    import numpy as np
    from scipy.stats import wilcoxon
    if len(differences) == 0:
        return {"n_folds": 0, "mean_difference": float("nan"), "n_better": 0,
                "wilcoxon_significance_probability": float("nan")}
    wilcoxon_significance_probability = float(wilcoxon(differences).pvalue) if np.any(differences != 0) else 1.0
    return {"n_folds": len(differences), "mean_difference": float(differences.mean()),
            "n_better": int((differences > 0).sum()),
            "wilcoxon_significance_probability": wilcoxon_significance_probability}


def build_paired_difference_rows(scheme_name, summary_frame, split_names):
    paired_rows = []
    for group_name, suffixes in method_registry.COMPONENT_ABLATION_SUFFIXES_BY_GROUP.items():
        complete_splits = find_complete_splits(summary_frame, group_name, split_names)
        for suffix in suffixes:
            for metric_key in PAIRED_METRIC_KEYS:
                paired_rows.append({"group": group_name, "variant": suffix, "metric": metric_key,
                                    "splits": " ".join(complete_splits), **summarize_paired_differences(
                                        compute_paired_differences(scheme_name, complete_splits,
                                                                   build_variant_method_name(suffix), metric_key))})
    return paired_rows


def format_number(value, digits=4, sign=False):
    if value != value:    # NaN
        return "–"
    return f"{value:+.{digits}f}" if sign else f"{value:.{digits}f}"


def format_group_section(summary_frame, paired_frame, group_name, split_names):
    group_frame = summary_frame[summary_frame["group"] == group_name]
    variant_labels = (REFERENCE_LABEL,) + method_registry.COMPONENT_ABLATION_SUFFIXES_BY_GROUP[group_name]
    markdown_parts = [f"## {group_name}: {DESCRIPTION_BY_GROUP[group_name]}\n"]
    complete_splits = find_complete_splits(summary_frame, group_name, split_names)
    if complete_splits:
        complete_frame = group_frame[group_frame["split"].isin(complete_splits)]
        table_lines = ["| variant | min seeds | AUC U | AUC D | AUC H | AUC MIX | AUPR MIX | validation AUC | "
                       "Δ AUC MIX | folds better | p | Δ AUC D | folds better | p |",
                       "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for variant_label in variant_labels:
            variant_frame = complete_frame[complete_frame["variant"] == variant_label]
            auc_by_test_set = {test_set_name: variant_frame[variant_frame["test_set"] == test_set_name][
                "auc_mean"].mean() for test_set_name in TEST_SET_NAMES}
            mixed_frame = variant_frame[variant_frame["test_set"] == "test_mixed"]
            cell_texts = [str(int(mixed_frame["n_seeds"].min()))] + [
                format_number(auc_by_test_set[test_set_name]) for test_set_name in TEST_SET_NAMES] + [
                format_number(mixed_frame["aupr_mean"].mean()), format_number(mixed_frame["validation_auc_mean"].mean())]
            for metric_key in ("auc_test_mixed", "auc_test_degree_matched"):
                if variant_label == REFERENCE_LABEL:
                    cell_texts += ["–", "–", "–"]
                    continue
                paired_row = paired_frame[(paired_frame["group"] == group_name) &
                                          (paired_frame["variant"] == variant_label) &
                                          (paired_frame["metric"] == metric_key)].iloc[0]
                cell_texts += [format_number(paired_row["mean_difference"], sign=True),
                               f"{paired_row['n_better']}/{paired_row['n_folds']}",
                               format_number(paired_row["wilcoxon_significance_probability"], digits=3)]
            table_lines.append(f"| {variant_label} | " + " | ".join(cell_texts) + " |")
        split_count_text = "the split" if len(complete_splits) == 1 else f"the {len(complete_splits)} splits"
        markdown_parts.append(f"Mean over {split_count_text} where every variant is saved ({', '.join(complete_splits)}). "
                              "Δ: variant - reference on the same (split, seed, fold), pooled; p: Wilcoxon signed-rank."
                              "\n\n" + "\n".join(table_lines) + "\n")
    else:
        markdown_parts.append("No split has the reference model and every variant saved yet: no mean over the splits.\n")
    for split_name in split_names:
        split_frame = group_frame[group_frame["split"] == split_name]
        if split_frame.empty:
            continue
        table_lines = ["| variant | seeds | AUC U | AUC D | AUC H | AUC MIX | AUPR MIX | validation AUC |",
                       "|---|---|---|---|---|---|---|---|"]
        for variant_label in variant_labels:
            variant_frame = split_frame[split_frame["variant"] == variant_label].set_index("test_set")
            if variant_frame.empty:
                table_lines.append(f"| {variant_label} | – |" + " – |" * 6)
                continue
            table_lines.append(
                f"| {variant_label} | {int(variant_frame['n_seeds'].iloc[0])} | " +
                " | ".join(format_number(variant_frame.loc[test_set_name, "auc_mean"])
                           for test_set_name in TEST_SET_NAMES) +
                f" | {format_number(variant_frame.loc['test_mixed', 'aupr_mean'])} | "
                f"{format_number(variant_frame.loc['test_mixed', 'validation_auc_mean'])} |")
        markdown_parts.append(f"### {split_name}\n\n" + "\n".join(table_lines) + "\n")
    return "\n".join(markdown_parts)


def summarize_component_ablation(scheme_name):
    import pandas as pd
    split_names = [split_name for split_name in scheme_layout.ALL_SPLIT_NAMES if os.path.exists(os.path.join(
        scheme_layout.build_fold_input_dir(scheme_name), f"{split_name}_fold1.npz"))]
    summary_frame = pd.DataFrame(build_summary_rows(scheme_name, split_names),
                                 columns=["group", "variant", "split", "method", "test_set", "paper_label", "n_seeds",
                                          "auc_mean", "auc_sd", "aupr_mean", "aupr_sd", "validation_auc_mean",
                                          "n_validation_folds"])
    paired_frame = pd.DataFrame(build_paired_difference_rows(scheme_name, summary_frame, split_names),
                                columns=["group", "variant", "metric", "splits", "n_folds", "mean_difference",
                                         "n_better", "wilcoxon_significance_probability"])
    scheme_dir = scheme_layout.build_scheme_dir(scheme_name)
    summary_frame.to_csv(os.path.join(scheme_dir, "component_ablation_summary.csv"), index=False)
    paired_frame.to_csv(os.path.join(scheme_dir, "component_ablation_paired_differences.csv"), index=False)
    markdown_parts = [f"# {scheme_name}: component ablation of our model, test AUC / AUPR, fold mean (mean over the "
                      f"seeds with 5 folds saved)\n",
                      f"Reference model: {method_registry.REFERENCE_METHOD_NAME} (variant "
                      f"{method_registry.REFERENCE_VARIANT_TAG}). Each variant changes one setting of it; every other "
                      f"setting is the reference model's. Validation AUC: best epoch of early stopping on the "
                      f"validation hold-out of the training pairs (no test pair read).\n"]
    markdown_parts += [format_group_section(summary_frame, paired_frame, group_name, split_names)
                       for group_name in method_registry.COMPONENT_ABLATION_SUFFIXES_BY_GROUP]
    summary_markdown_path = os.path.join(scheme_dir, "component_ablation_summary.md")
    with open(summary_markdown_path, "w") as markdown_file:
        markdown_file.write("\n".join(markdown_parts))
    print(f"{scheme_name}: component ablation of {len(split_names)} splits -> {summary_markdown_path}", flush=True)


if __name__ == "__main__":
    summarize_component_ablation(sys.argv[1])
