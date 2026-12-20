"""Compare the reference scheme's saved test scores with the reported runs' (project environment).

    python negative_ratio_ablation/check_reference_reproduction.py [--splits <split> ...] [--methods <method> ...]

The reference scheme (ratio_1_heuristic_top_10) scores the reported test pairs, so on the CPU of the reported runs
every deterministic method reproduces the reported scores (cache/published_baselines/<method>/, our model's
cache/cross_fitted_ldagm_<final variant>_*.npz) bit for bit. On another machine or a GPU, floating-point order changes
the scores slightly: the table gives the largest score difference and the AUC difference per test set.
"""
import argparse
import os
import sys

ABLATION_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ABLATION_DIR)
import method_registry  # noqa: E402
import run_our_model  # noqa: E402
import scheme_layout  # noqa: E402

TEST_SET_NAMES = ("test_uniform", "test_degree_matched", "test_heuristic", "test_mixed")
REFERENCE_SCHEME_NAME = scheme_layout.build_scheme_name(scheme_layout.REFERENCE_TEST_NEGATIVE_RATIO,
                                                        scheme_layout.REFERENCE_HEURISTIC_TOP_RATE)


def load_reported_scores(score_method_name, split_name, seed_index, fold_number):
    """{test set name: (scores, labels)} of the reported run, or None when it is not on this machine."""
    import numpy as np
    if score_method_name == run_our_model.METHOD_NAME:
        path = os.path.join(scheme_layout.REPOSITORY_ROOT, "cache", f"cross_fitted_ldagm_{run_our_model.FINAL_VARIANT_TAG}_"
                            f"{split_name}_seed{seed_index}_fold{fold_number}.npz")
        score_suffix = "logits"
    else:
        path = os.path.join(scheme_layout.REPOSITORY_ROOT, "cache", "published_baselines", score_method_name,
                            f"{score_method_name}_{split_name}_seed{seed_index}_fold{fold_number}.npz")
        score_suffix = "scores"
    if not os.path.exists(path):
        return None
    with np.load(path) as reported_file:
        return {test_set_name: (reported_file[f"{test_set_name}_{score_suffix}"].astype(np.float64),
                                reported_file[f"{test_set_name}_labels"]) for test_set_name in TEST_SET_NAMES}


def compare_with_reported(split_names, method_names, seed_index=0):
    import numpy as np
    from sklearn.metrics import roc_auc_score
    is_every_score_equal = True
    for method_name in method_names:
        score_method_name = method_registry.METHODS[method_name].score_method_name
        for split_name in split_names:
            for fold_number in range(1, 6):
                scheme_path = os.path.join(scheme_layout.build_result_dir(REFERENCE_SCHEME_NAME), score_method_name,
                                           f"{score_method_name}_{split_name}_seed{seed_index}_fold{fold_number}.npz")
                reported_scores_by_set = load_reported_scores(score_method_name, split_name, seed_index, fold_number)
                if not os.path.exists(scheme_path) or reported_scores_by_set is None:
                    continue
                with np.load(scheme_path) as scheme_file:
                    comparisons = []
                    for test_set_name in TEST_SET_NAMES:
                        scheme_scores = scheme_file[f"{test_set_name}_scores"].astype(np.float64)
                        reported_scores, labels = reported_scores_by_set[test_set_name]
                        assert np.array_equal(scheme_file[f"{test_set_name}_labels"], labels)
                        is_equal = np.array_equal(scheme_scores, reported_scores)
                        is_every_score_equal &= is_equal
                        auc_difference = roc_auc_score(labels, scheme_scores) - roc_auc_score(labels, reported_scores)
                        comparisons.append(f"{test_set_name.replace('test_', '')} "
                                           f"{'identical' if is_equal else f'max |d| {np.abs(scheme_scores - reported_scores).max():.2e}, d AUC {auc_difference:+.4f}'}")
                print(f"{method_name:18s} {split_name} fold{fold_number}: " + "; ".join(comparisons), flush=True)
    return is_every_score_equal


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--splits", nargs="+", default=list(scheme_layout.LEAF_SPLIT_NAMES))
    parser.add_argument("--methods", nargs="+", default=list(method_registry.DEFAULT_METHOD_ORDER))
    arguments = parser.parse_args()
    sys.exit(0 if compare_with_reported(arguments.splits, arguments.methods) else 1)
