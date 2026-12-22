"""Tables of the size ablation of our model (run_dimension_ablation.py) on a scheme (project environment).

    python negative_ratio_ablation/summarize_dimension_ablation.py <scheme name>
      -> cache/negative_ratio_ablation/<scheme>/dimension_ablation_summary.csv   one row per (dimension, size, split,
             test set): n seeds, AUC and AUPR mean and sd over the seeds of the 5-fold mean, embedding devices
         cache/negative_ratio_ablation/<scheme>/dimension_ablation_summary.md    per dimension: AUC and AUPR by size,
             first the mean over the splits where every size is saved, then each split

A size counts with its seeds whose five folds are all saved (summarize_ablation.compute_method_rows). The final model's
own size of a dimension is the run of cross_fitted_ldagm, marked "(final model)". The best value of a column is in
bold. A split whose sizes read node embeddings trained on different devices is flagged: their differences then mix
the size with the device.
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
METRIC_NAMES = ("auc", "aupr")
DESCRIPTION_BY_DIMENSION = {
    "hidden_dim": "LDAGM width (both branches projected to it and summed); masked VGAE output size kept at 128",
    "node_embedding_dim": "masked VGAE output size (mu); LDAGM width kept at 50",
}


def build_dimension_sizes(dimension_name):
    """The sizes of a dimension's tables, ascending: DIMENSION_ABLATION_SIZES and the final model's size."""
    return sorted(set(method_registry.DIMENSION_ABLATION_SIZES) |
                  {method_registry.FINAL_MODEL_SIZE_BY_DIMENSION[dimension_name]})


def load_embedding_devices(scheme_name, split_name, method_name):
    """Sorted embedding_device values recorded in the method's saved folds of the split."""
    embedding_devices = set()
    for record_path in glob.glob(os.path.join(scheme_layout.build_result_dir(scheme_name), method_name,
                                              f"{method_name}_{split_name}_seed*_fold*.json")):
        with open(record_path) as record_file:
            embedding_devices.add(json.load(record_file).get("embedding_device", "unknown"))
    return sorted(embedding_devices)


def build_summary_rows(scheme_name, split_names):
    summary_rows = []
    for dimension_name in method_registry.FINAL_MODEL_SIZE_BY_DIMENSION:
        for size in build_dimension_sizes(dimension_name):
            method_name = method_registry.build_dimension_ablation_method_name(dimension_name, size)
            for split_name in split_names:
                embedding_devices = load_embedding_devices(scheme_name, split_name, method_name)
                for method_row in summarize_ablation.compute_method_rows(scheme_name, split_name, method_name):
                    summary_rows.append({"dimension": dimension_name, "size": size,
                                         "is_final_model_size": method_name == "cross_fitted_ldagm",
                                         **method_row, "embedding_devices": " ".join(embedding_devices)})
    return summary_rows


def format_size_label(dimension_name, size):
    is_final_model_size = size == method_registry.FINAL_MODEL_SIZE_BY_DIMENSION[dimension_name]
    return f"{size} (final model)" if is_final_model_size else str(size)


def format_size_table(dimension_name, metric_values_by_size, seed_counts_by_size):
    """Markdown table, one row per size: AUC then AUPR of the four test sets. metric_values_by_size: {size:
    {(metric, test set): value}} (a missing size or value is shown as a dash); seed_counts_by_size: {size: text}."""
    column_keys = [(metric_name, test_set_name) for metric_name in METRIC_NAMES for test_set_name in TEST_SET_NAMES]
    best_text_by_column = {}
    for column_key in column_keys:
        column_values = [metric_values[column_key] for metric_values in metric_values_by_size.values()
                         if column_key in metric_values]
        if column_values:
            best_text_by_column[column_key] = f"{max(column_values):.4f}"
    table_lines = ["| size | seeds | " + " | ".join(f"{metric_name.upper()} {PAPER_LABEL_BY_TEST_SET[test_set_name]}"
                                                    for metric_name, test_set_name in column_keys) + " |",
                   "|---|---|" + "---|" * len(column_keys)]
    for size in build_dimension_sizes(dimension_name):
        metric_values = metric_values_by_size.get(size, {})
        cell_texts = []
        for column_key in column_keys:
            if column_key not in metric_values:
                cell_texts.append("–")
                continue
            value_text = f"{metric_values[column_key]:.4f}"
            cell_texts.append(f"**{value_text}**" if value_text == best_text_by_column[column_key] else value_text)
        table_lines.append(f"| {format_size_label(dimension_name, size)} | {seed_counts_by_size.get(size, '–')} | " +
                           " | ".join(cell_texts) + " |")
    return "\n".join(table_lines)


def format_dimension_section(summary_frame, dimension_name, split_names):
    dimension_frame = summary_frame[summary_frame["dimension"] == dimension_name]
    sizes = build_dimension_sizes(dimension_name)
    markdown_parts = [f"## {dimension_name}: {DESCRIPTION_BY_DIMENSION[dimension_name]}\n"]
    complete_splits = [split_name for split_name in split_names
                       if set(dimension_frame[dimension_frame["split"] == split_name]["size"]) >= set(sizes)]
    if complete_splits:
        complete_frame = dimension_frame[dimension_frame["split"].isin(complete_splits)]
        mean_values_by_size = {
            size: {(metric_name, test_set_name): complete_frame[(complete_frame["size"] == size) &
                                                                (complete_frame["test_set"] == test_set_name)][
                       f"{metric_name}_mean"].mean()
                   for metric_name in METRIC_NAMES for test_set_name in TEST_SET_NAMES} for size in sizes}
        seed_counts_by_size = {size: "/".join(str(int(count)) for count in complete_frame[
            (complete_frame["size"] == size) & (complete_frame["test_set"] == TEST_SET_NAMES[0])]["n_seeds"])
            for size in sizes}
        split_count_text = "the split" if len(complete_splits) == 1 else f"the {len(complete_splits)} splits"
        markdown_parts.append(f"Mean over {split_count_text} where every size is saved "
                              f"({', '.join(complete_splits)}); seeds per split\n\n" +
                              format_size_table(dimension_name, mean_values_by_size, seed_counts_by_size) + "\n")
    else:
        markdown_parts.append("No split has every size saved yet: no mean over the splits.\n")
    for split_name in split_names:
        split_frame = dimension_frame[dimension_frame["split"] == split_name]
        metric_values_by_size, seed_counts_by_size, devices_by_size = {}, {}, {}
        for size, size_frame in split_frame.groupby("size"):
            size_frame = size_frame.set_index("test_set")
            metric_values_by_size[size] = {(metric_name, test_set_name): size_frame.loc[test_set_name,
                                                                                         f"{metric_name}_mean"]
                                           for metric_name in METRIC_NAMES for test_set_name in TEST_SET_NAMES}
            seed_counts_by_size[size] = str(int(size_frame["n_seeds"].iloc[0]))
            devices_by_size[size] = size_frame["embedding_devices"].iloc[0]
        markdown_parts.append(f"### {split_name}\n\n" + format_size_table(dimension_name, metric_values_by_size,
                                                                          seed_counts_by_size) + "\n")
        if len(set(devices_by_size.values())) > 1:
            markdown_parts.append("Warning: the sizes' node embeddings come from different devices (" +
                                  ", ".join(f"{size}: {devices}" for size, devices in devices_by_size.items()) +
                                  "): their differences mix the size with the device.\n")
    return "\n".join(markdown_parts)


def summarize_dimension_ablation(scheme_name):
    import pandas as pd
    split_names = [split_name for split_name in scheme_layout.LEAF_SPLIT_NAMES if os.path.exists(os.path.join(
        scheme_layout.build_fold_input_dir(scheme_name), f"{split_name}_fold1.npz"))]
    summary_frame = pd.DataFrame(build_summary_rows(scheme_name, split_names),
                                 columns=["dimension", "size", "is_final_model_size", "split", "method", "test_set",
                                          "paper_label", "n_seeds", "auc_mean", "auc_sd", "aupr_mean", "aupr_sd",
                                          "embedding_devices"])
    scheme_dir = scheme_layout.build_scheme_dir(scheme_name)
    summary_frame.to_csv(os.path.join(scheme_dir, "dimension_ablation_summary.csv"), index=False)
    markdown_parts = [f"# {scheme_name}: size ablation of our model, test AUC / AUPR, fold mean (mean over the seeds "
                      f"with 5 folds saved)\n",
                      "One size changed at a time; every other setting is the final model's (3 scores, cross-fitting, "
                      "early stopping on a validation hold-out of the training pairs).\n"]
    markdown_parts += [format_dimension_section(summary_frame, dimension_name, split_names)
                       for dimension_name in method_registry.FINAL_MODEL_SIZE_BY_DIMENSION]
    summary_markdown_path = os.path.join(scheme_dir, "dimension_ablation_summary.md")
    with open(summary_markdown_path, "w") as markdown_file:
        markdown_file.write("\n".join(markdown_parts))
    print(f"{scheme_name}: size ablation of {len(split_names)} splits -> {summary_markdown_path}", flush=True)


if __name__ == "__main__":
    summarize_dimension_ablation(sys.argv[1])
