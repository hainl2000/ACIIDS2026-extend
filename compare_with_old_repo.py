"""Compare with the old repo's results: per variant, split and fold, the test labels (must be equal), the largest test
logit difference and the AUCs, against the old fold caches (../ACIIDS2026/cache/nodein_<old tag>_<split>_s<k>_f<k>.npz,
written by the old experiments/nodein.py run_streams).

The moved code was bit-identical to them (checked 2026-12-10: every logit difference 0). Since the unused
label-attention layers of the old model are no longer built (2026-12-10), the LDAGM network starts from other random
weights, so logits and AUCs differ by the seed noise of one training run.

    python compare_with_old_repo.py [seed index, default 0]   -> logs/old_repo_comparison/summary.csv
"""
import os
import sys

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO_DIR)
os.chdir(REPO_DIR)

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import config
import dataset_files
from run_cross_validation import build_fold_result_path

OLD_CACHE_DIR = "../ACIIDS2026/cache"
OLD_VARIANT_TAG_BY_NEW_TAG = {
    "five_features_with_embeddings": "sel5-mu",
    "five_features_without_embeddings": "sel5-nomu",
    "eleven_features_with_embeddings": "frxm20",
    "eleven_features_without_embeddings": "ab-nomu",
    "thirteen_features_without_embeddings": "frm20",
}


def load_old_fold_result(old_variant_tag, split_name, seed_index, fold_index):
    """{paper label: (labels, logits)} of an old fold cache, or None. The old caches are pickled dicts written by the
    old repo (trusted local files)."""
    path = f"{OLD_CACHE_DIR}/nodein_{old_variant_tag}_{split_name}_s{seed_index}_f{fold_index + 1}.npz"
    if not os.path.exists(path):
        return None
    old_fold_record = np.load(path, allow_pickle=True)["rec"].item()
    return {paper_label: (old_fold_record["y"][paper_label], old_fold_record["noval"][paper_label])
            for paper_label in old_fold_record["noval"]}


def build_comparison_table(seed_index):
    comparison_rows = []
    for new_variant_tag, old_variant_tag in OLD_VARIANT_TAG_BY_NEW_TAG.items():
        for split_name in config.SPLITS:
            for fold_index in range(dataset_files.load_n_folds(split_name)):
                new_path = build_fold_result_path(new_variant_tag, split_name, seed_index, fold_index)
                old_fold_result = load_old_fold_result(old_variant_tag, split_name, seed_index, fold_index)
                if old_fold_result is None or not os.path.exists(new_path):
                    continue
                new_fold_result = np.load(new_path)
                for set_name in config.TEST_SET_NAMES:
                    paper_label = config.PAPER_LABEL_BY_TEST_SET[set_name]
                    if paper_label not in old_fold_result:
                        continue
                    old_labels, old_logits = old_fold_result[paper_label]
                    new_labels, new_logits = new_fold_result[f"{set_name}_labels"], new_fold_result[f"{set_name}_logits"]
                    comparison_rows.append({
                        "variant": new_variant_tag, "old_variant": old_variant_tag, "split": split_name,
                        "fold_number": fold_index + 1, "test_set": set_name, "paper_label": paper_label,
                        "labels_equal": bool(np.array_equal(new_labels, old_labels)),
                        "max_abs_logit_difference": float(np.max(np.abs(new_logits - old_logits))),
                        "new_auc": roc_auc_score(new_labels, new_logits),
                        "old_auc": roc_auc_score(old_labels, old_logits)})
    return pd.DataFrame(comparison_rows)


if __name__ == "__main__":
    seed_index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    comparison_table = build_comparison_table(seed_index)
    output_dir = f"{config.LOG_DIR}/old_repo_comparison"
    os.makedirs(output_dir, exist_ok=True)
    comparison_table.to_csv(f"{output_dir}/summary.csv", index=False)
    per_split_table = comparison_table.groupby(["variant", "split"]).agg(
        n_folds=("fold_number", "nunique"), labels_equal=("labels_equal", "all"),
        max_abs_logit_difference=("max_abs_logit_difference", "max"))
    mixed_auc_table = (comparison_table[comparison_table.test_set == "test_mixed"]
                       .groupby(["variant", "split"])[["new_auc", "old_auc"]].mean())
    print(per_split_table.join(mixed_auc_table.rename(columns={"new_auc": "new_mix_auc", "old_auc": "old_mix_auc"}))
          .to_string(float_format=lambda number: f"{number:.6g}"))
