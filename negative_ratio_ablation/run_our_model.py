"""Our model (cross-fitted LDAGM, the final variant) on one split of a test-negative scheme, with its test scores saved
in the format of every baseline (project environment).

    python negative_ratio_ablation/run_our_model.py <split> --scheme <scheme name> [--seeds 0] [--folds 1,2]
                                                    [--device cpu|cuda] [--variant <tag of config.VARIANTS_BY_TAG>]
                                                    [--method-name <name of its score files>]
      -> cache/negative_ratio_ablation/<scheme>/results/<method name>/
             <method name>_<split>_seed<k>_fold<k>.{npz,json}     <test set>_scores (logits), <test set>_labels
         cache/negative_ratio_ablation/<scheme>/results/<method name>_runs/   run_fold's own result files
The method name defaults to cross_fitted_ldagm (the final variant); method_registry.OUR_MODEL_VARIANT_TAG_BY_METHOD
gives each variant run in the ablation its own name.

run_cross_validation.run_fold trains and tests one fold. Its test pairs come from dataset_files.build_pairs_by_set,
which reads the scheme's test negatives (ACIIDS_TEST_NEGATIVE_DIR), and its result file is moved into the scheme's
folder, so a scheme never reads another's cached result. The node embeddings do not depend on the test negatives
(the cross-fitting plan reads the training pairs and the graph without test links only): every scheme shares
cache/node_embeddings/. On the CPU the logits of a pair do not depend on which other pairs are scored, so the reference
scheme reproduces the reported logits. --device cuda trains the node-embedding models on the GPU (config.EMBEDDING_DEVICE;
their caches get a _cuda name); the pair classifier stays on the CPU, as in run_experiments.py.
"""
import argparse
import json
import os
import sys
import time

ABLATION_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ABLATION_DIR)
import scheme_layout  # noqa: E402

METHOD_NAME = "cross_fitted_ldagm"
FINAL_VARIANT_TAG = "five_features_with_embeddings_test_reads_chunk_graph_mean_without_mirna_scores_with_early_stopping"


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("split_name")
    parser.add_argument("--scheme", required=True, help="scheme name (scheme_layout.build_scheme_name)")
    parser.add_argument("--seeds", default="0", help="comma-separated seed indices")
    parser.add_argument("--folds", default="", help="comma-separated fold numbers (1-based); default every fold")
    parser.add_argument("--device", default="cpu", help="device of the node-embedding models: cpu, cuda or cuda:<k>")
    parser.add_argument("--variant", default=FINAL_VARIANT_TAG)
    parser.add_argument("--method-name", default=METHOD_NAME, help="name of the score files and their folder")
    return parser.parse_args()


def run_our_model(split_name, scheme_name, seed_indices, fold_indices, variant_tag, method_name=METHOD_NAME):
    """run_fold of every requested fold whose scores are not saved yet, then its scores saved. The environment of
    scheme_layout.build_scheme_environment must be set before this module's project imports."""
    import numpy as np

    import config
    import dataset_files
    import run_cross_validation
    sys.path.insert(0, os.path.join(scheme_layout.REPOSITORY_ROOT, "published_baselines"))
    import fold_arrays
    assert os.path.abspath(fold_arrays.RESULT_CACHE_DIR) == os.path.abspath(scheme_layout.build_result_dir(
        scheme_name)), "set the scheme environment before importing fold_arrays"
    run_dir = os.path.join(scheme_layout.build_result_dir(scheme_name), f"{method_name}_runs")

    def build_scheme_fold_result_path(tag, split, seed_index, fold_index):
        return (f"{run_dir}/{run_cross_validation.MODEL_NAME}_{tag}_{split}_seed{seed_index}_fold{fold_index + 1}"
                f"{run_cross_validation.build_device_suffix(tag)}.npz")
    run_cross_validation.build_fold_result_path = build_scheme_fold_result_path
    split_context = run_cross_validation.build_split_context(split_name)
    for seed_index in seed_indices:
        for fold_index in (fold_indices if fold_indices else range(dataset_files.load_n_folds(split_name))):
            if fold_arrays.is_fold_done(method_name, split_name, seed_index, fold_index):
                with open(fold_arrays.build_result_path(method_name, split_name, seed_index, fold_index, "json")) as \
                        record_file:
                    saved_variant_tag = json.load(record_file).get("variant")
                if saved_variant_tag == variant_tag:
                    continue
                print(f"  {method_name} {split_name} seed{seed_index} fold{fold_index + 1}: saved scores are of "
                      f"{saved_variant_tag}, run again with {variant_tag}", flush=True)
            start_time = time.time()
            fold_result = run_cross_validation.run_fold(variant_tag, split_name, fold_index, seed_index, split_context)
            fold_inputs = fold_arrays.load_fold_arrays(split_name, fold_index)
            pairs_by_set, labels_by_set = dataset_files.build_pairs_by_set(
                split_name, fold_index, split_context.degree_matched_negative_pairs)
            scores_by_set = {}
            for test_set_name in fold_arrays.TEST_SET_NAMES:
                assert np.array_equal(pairs_by_set[test_set_name], fold_inputs[f"{test_set_name}_pairs"]), \
                    f"{test_set_name}: our model's pairs differ from the scheme's fold inputs"
                assert np.array_equal(fold_result[f"{test_set_name}_labels"], fold_inputs[f"{test_set_name}_labels"])
                scores_by_set[test_set_name] = fold_result[f"{test_set_name}_logits"].astype(np.float64)
            fold_arrays.save_fold_scores(method_name, split_name, seed_index, fold_index, scores_by_set, fold_inputs,
                                         {"variant": variant_tag, "embedding_device": config.EMBEDDING_DEVICE,
                                          "seconds": round(time.time() - start_time, 1)})


if __name__ == "__main__":
    arguments = parse_arguments()
    os.environ.update(scheme_layout.build_scheme_environment(arguments.scheme, arguments.split_name))
    os.environ["ACIIDS_EMBEDDING_DEVICE"] = arguments.device
    sys.path.insert(0, scheme_layout.REPOSITORY_ROOT)
    os.chdir(scheme_layout.REPOSITORY_ROOT)
    run_our_model(arguments.split_name, arguments.scheme, [int(seed) for seed in arguments.seeds.split(",")],
                  [int(fold) - 1 for fold in arguments.folds.split(",") if fold], arguments.variant,
                  arguments.method_name)
