"""Statistics of the five published datasets and of their leaf splits, next to our two leaf splits.

    python published_baselines/compute_paper_dataset_statistics.py
      -> logs/paper_datasets/dataset_statistics.csv     one row per dataset, as published (our splits: their source)
         logs/paper_datasets/leaf_split_statistics.csv  one row per leaf split (fold means)
         logs/paper_datasets/dataset_statistics.md      both tables in Markdown

Reads data/paper_datasets/ (built by build_paper_dataset_splits.py), data/our_dataset/<split>/index/split_report.json
and, for the source of our splits, ../ACIIDS2026/our_dataset/dataset{1,2}_v2026.

Hierarchy columns (diseases with a DOID):
  ancestor_pairs_labelled_share  over every (positive (l, d), dataset disease a that is a DO ancestor of d): the share
                                 with (l, a) positive too (1.0 = labels propagated to ancestors, as Fu)
  implied_positive_share         share of the positives (l, a) for which l has a positive d below a in the DO: under a
                                 random split such a test positive is implied by a training one when (l, d) is training
miRNA columns: the four MeSH-named datasets carry the miRNA layer of public_mirna_links.py (mirna_source):
  positives_with_mirna_path_share  share of the lncRNA-disease positives joined by at least one lncRNA-miRNA-disease
                                   path; pairs_with_mirna_path_share: the same over all pairs
"""
import json
import os
import sys

REPOSITORY_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, REPOSITORY_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPOSITORY_ROOT)

import numpy as np
import pandas as pd

import config
import disease_ontology
import leaf_splits
import paper_datasets

STATISTICS_DIR = f"{config.LOG_DIR}/paper_datasets"
OUR_LEAF_SPLITS = {"dataset1_v2026_leaf": ("dataset1_v2026", "ours (Fu v2026)", "our model"),
                   "dataset2_v2026_leaf": ("dataset2_v2026", "ours (Zhou v2026)", "our model")}


def _read_adjacency_csv(path):
    return pd.read_csv(path, index_col="0").to_numpy(dtype=float)


def compute_dataset_statistics(dataset_label, used_by, disease_vocabulary, mirna_source, lncrna_disease_adjacency,
                               lncrna_mirna_adjacency, mirna_disease_adjacency, disease_doids, doid_mapping_rules,
                               disease_ontology_graph):
    """One row of dataset_statistics.csv (dict)."""
    n_lncrnas, n_diseases = lncrna_disease_adjacency.shape
    lncrna_degrees, disease_degrees = lncrna_disease_adjacency.sum(1), lncrna_disease_adjacency.sum(0)
    disease_ancestor_matrix = leaf_splits.build_disease_ancestor_matrix_from_doids(disease_doids,
                                                                                    disease_ontology_graph)
    ancestor_pair_counts = lncrna_disease_adjacency @ disease_ancestor_matrix   # [l, a] = positives of l below a
    n_ancestor_pairs = ancestor_pair_counts.sum()
    n_labelled_ancestor_pairs = (ancestor_pair_counts * lncrna_disease_adjacency).sum()
    n_positives = lncrna_disease_adjacency.sum()
    mapping_rule_counts = pd.Series(doid_mapping_rules).value_counts().to_dict()
    mapped_doids = [disease_doid for disease_doid in disease_doids if disease_doid is not None]
    has_mirna_path = (lncrna_mirna_adjacency @ mirna_disease_adjacency) > 0
    return {
        "dataset": dataset_label, "used_by": used_by, "disease_vocabulary": disease_vocabulary,
        "n_lncrnas": n_lncrnas, "n_diseases": n_diseases, "n_mirnas": lncrna_mirna_adjacency.shape[1],
        "n_lncrna_disease_links": int(n_positives),
        "density_percent": round(100 * n_positives / (n_lncrnas * n_diseases), 3),
        "lncrna_degree_mean": round(lncrna_degrees.mean(), 2), "lncrna_degree_median": float(np.median(lncrna_degrees)),
        "lncrna_degree_max": int(lncrna_degrees.max()),
        "lncrnas_with_one_link_share": round(float((lncrna_degrees == 1).mean()), 3),
        "lncrnas_without_link": int((lncrna_degrees == 0).sum()),
        "disease_degree_mean": round(disease_degrees.mean(), 2),
        "disease_degree_median": float(np.median(disease_degrees)), "disease_degree_max": int(disease_degrees.max()),
        "diseases_with_one_link_share": round(float((disease_degrees == 1).mean()), 3),
        "diseases_without_link": int((disease_degrees == 0).sum()),
        "mirna_source": mirna_source,
        "n_lncrna_mirna_links": int(lncrna_mirna_adjacency.sum()), "n_mirna_disease_links": int(mirna_disease_adjacency.sum()),
        "lncrnas_with_mirna_link": int((lncrna_mirna_adjacency.sum(1) > 0).sum()),
        "diseases_with_mirna_link": int((mirna_disease_adjacency.sum(0) > 0).sum()),
        "mirnas_linked_to_both": int(((lncrna_mirna_adjacency.sum(0) > 0) & (mirna_disease_adjacency.sum(1) > 0)).sum()),
        "positives_with_mirna_path_share": round(float(has_mirna_path[lncrna_disease_adjacency > 0].mean()), 3),
        "pairs_with_mirna_path_share": round(float(has_mirna_path.mean()), 3),
        "diseases_with_doid": len(mapped_doids), "diseases_with_doid_share": round(len(mapped_doids) / n_diseases, 3),
        "repeated_doids": len(mapped_doids) - len(set(mapped_doids)),
        "doid_mapping_rules": "; ".join(f"{rule} {count}" for rule, count in sorted(mapping_rule_counts.items())),
        "ancestor_pairs_labelled_share": round(float(n_labelled_ancestor_pairs / n_ancestor_pairs), 3)
        if n_ancestor_pairs else float("nan"),
        "implied_positive_share": round(float(((ancestor_pair_counts > 0) & (lncrna_disease_adjacency > 0)).sum()
                                              / n_positives), 3)}


def compute_leaf_split_statistics(split_label, split_report, n_mirnas):
    """One row of leaf_split_statistics.csv (dict): fold means of index/split_report.json."""
    fold_reports = split_report["folds"]

    def compute_fold_mean(key):
        return float(np.mean([fold_report[key] for fold_report in fold_reports]))
    test_positive_counts = [fold_report["test_pos"] for fold_report in fold_reports]
    leaf_split_row = {
        "split": split_label, "labels": split_report.get("split", ""),
        "n_positives": fold_reports[0]["test_pos"] + fold_reports[0]["train_pos"],
        "completed_positives": split_report["implicit_added"], "n_leaves": split_report["leaves"],
        "test_positives_mean": round(compute_fold_mean("test_pos"), 1),
        "test_positives_range": f"{min(test_positive_counts)}-{max(test_positive_counts)}",
        "test_leaves_mean": round(compute_fold_mean("test_leaves"), 1),
        "train_positives_mean": round(compute_fold_mean("train_pos"), 1),
        "free_pair_share": round(compute_fold_mean("free_share"), 4)}
    for heuristic_name in leaf_splits.HEURISTIC_NAMES:
        leaf_split_row[f"H_share_{heuristic_name}"] = round(float(np.mean(
            [fold_report["H_heuristic_share"][heuristic_name] for fold_report in fold_reports])), 3)
    rule_names = ("degree", "3-path", "miRNA-path", "semantic") if n_mirnas else ("degree", "3-path", "semantic")
    for test_set_label in ("U", "D", "H"):
        for rule_name in rule_names:
            leaf_split_row[f"rule_auc_{test_set_label}_{rule_name}"] = round(float(np.mean(
                [fold_report[f"rule_auc_{test_set_label}"][rule_name] for fold_report in fold_reports])), 4)
    return leaf_split_row


def _format_markdown_table(frame, column_names):
    header_line = "| " + " | ".join(column_names) + " |"
    separator_line = "|" + "|".join("---" for _ in column_names) + "|"
    body_lines = ["| " + " | ".join("" if pd.isna(row[column_name]) else str(row[column_name])
                                   for column_name in column_names) + " |" for _, row in frame.iterrows()]
    return "\n".join([header_line, separator_line] + body_lines)


def run_paper_dataset_statistics():
    disease_ontology_graph = disease_ontology.load_disease_ontology_graph()
    dataset_rows, leaf_split_rows = [], []
    for dataset_name in paper_datasets.PAPER_DATASET_NAMES:
        dataset_dir = f"{paper_datasets.PAPER_DATASET_DIR}/{dataset_name}"
        disease_table = pd.read_csv(f"{dataset_dir}/basic/disease.csv")
        disease_doids = [disease_doid if isinstance(disease_doid, str) else None for disease_doid in disease_table["doid"]]
        lncrna_mirna_adjacency = _read_adjacency_csv(f"{dataset_dir}/interaction/lnc_mi.csv")
        used_by = {"fu_benchmark": "GCHIRFLDA, MVIGCN", "lncrnadisease_benchmark": "LDA-VGHB, LDA-GARB",
                   "mndr_benchmark": "LDA-VGHB, LDA-GARB", "hgcmlda_dataset1": "HGCMLDA",
                   "hgcmlda_dataset2": "HGCMLDA"}[dataset_name]
        mirna_source = ("as published (starBase v2.0, HMDD v2.0)" if dataset_name == "fu_benchmark"
                        else "families of ENCORI (CLIP >= 1) and HMDD v4.0 linked to the dataset")
        dataset_rows.append(compute_dataset_statistics(
            dataset_name, used_by, "Disease Ontology" if dataset_name == "fu_benchmark" else "MeSH", mirna_source,
            _read_adjacency_csv(f"{dataset_dir}/interaction/lnc_di.csv"), lncrna_mirna_adjacency,
            _read_adjacency_csv(f"{dataset_dir}/interaction/mi_di.csv"), disease_doids,
            list(disease_table["doid_mapping_rule"]), disease_ontology_graph))
        with open(f"{dataset_dir}_leaf/index/split_report.json") as report_file:
            leaf_split_rows.append(compute_leaf_split_statistics(f"{dataset_name}_leaf", json.load(report_file),
                                                                 lncrna_mirna_adjacency.shape[1]))
    for split_name, (source_name, dataset_label, used_by) in OUR_LEAF_SPLITS.items():
        source_dir = f"{paper_datasets.OLD_REPO_DATASET_DIR}/{source_name}"
        lncrna_disease_frame = pd.read_csv(f"{source_dir}/interaction/lnc_di.csv", index_col="0")
        lncrna_mirna_adjacency = _read_adjacency_csv(f"{source_dir}/interaction/lnc_mi.csv")
        disease_doids = list(lncrna_disease_frame.columns)
        dataset_rows.append(compute_dataset_statistics(
            f"{source_name} ({dataset_label})", used_by, "Disease Ontology",
            "benchmark miRNAs; links + ENCORI (CLIP >= 1), HMDD v4.0", lncrna_disease_frame.to_numpy(dtype=float),
            lncrna_mirna_adjacency, _read_adjacency_csv(f"{source_dir}/interaction/mi_di.csv"), disease_doids,
            ["doid"] * len(disease_doids), disease_ontology_graph))
        with open(f"{config.DATASET_DIR}/{split_name}/index/split_report.json") as report_file:
            leaf_split_rows.append(compute_leaf_split_statistics(f"{split_name} ({dataset_label})", json.load(report_file),
                                                                 lncrna_mirna_adjacency.shape[1]))
    os.makedirs(STATISTICS_DIR, exist_ok=True)
    dataset_frame, leaf_split_frame = pd.DataFrame(dataset_rows), pd.DataFrame(leaf_split_rows)
    dataset_frame.to_csv(f"{STATISTICS_DIR}/dataset_statistics.csv", index=False)
    leaf_split_frame.to_csv(f"{STATISTICS_DIR}/leaf_split_statistics.csv", index=False)
    markdown_text = "\n\n".join([
        "## Datasets as published", _format_markdown_table(dataset_frame, list(dataset_frame.columns)),
        "## Leaf splits (fold means)", _format_markdown_table(leaf_split_frame, list(leaf_split_frame.columns))])
    with open(f"{STATISTICS_DIR}/dataset_statistics.md", "w") as markdown_file:
        markdown_file.write(markdown_text + "\n")
    with pd.option_context("display.max_columns", None, "display.width", 250):
        print(dataset_frame.T.to_string())
        print(leaf_split_frame.T.to_string())


if __name__ == "__main__":
    run_paper_dataset_statistics()
