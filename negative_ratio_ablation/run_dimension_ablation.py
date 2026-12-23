"""Size ablation of our model on the six leaf splits, 1:1 clean test negatives (standard library only).

Two sizes of the final model are set to 32, 64, 128, 256 and 512, one at a time, the other kept at the final model's
value (method_registry.DIMENSION_ABLATION_SIZES):
    hidden_dim          LDAGM's width: the size both branches (the 3 scores and the pair's node embeddings) are projected
                        to and summed into (config.LDAGM_HIDDEN_DIM = 50 in the final model)
    node_embedding_dim  the masked VGAE's output size, the size of mu (config.EMBEDDING_DIM = 128 in the final model)

    python3 negative_ratio_ablation/run_dimension_ablation.py --python-paths negative_ratio_ablation/python_paths/server.json
        [--dimensions hidden_dim node_embedding_dim] [--sizes 32,64,128,256,512] [--splits all | <split> ...]
        [--seeds 0] [--folds 1,2] [--device cpu | cuda] [--n-jobs 1] [--n-gpu-jobs 1] [--old-repo-dir DIR] [--dry-run]

It runs run_ablation.py on the scheme ratio_1_heuristic_top_10_without_training_negatives_without_repeated_negatives
(--exclude-training-negatives --drop-repeated-negatives: the 1:1 scheme of the ratio ablation, so the baselines'
scores of that scheme are on the same test pairs) with the final model (cross_fitted_ldagm, the run of both
dimensions' final sizes; its saved folds are kept) and one method per other size
(method_registry.build_dimension_ablation_method_name), then summarize_dimension_ablation.py. A method skips its saved
folds, so a stopped run resumes when started again.

Every other setting is the final model's: the 3 scores, cross-fitting, test pairs reading the chunk-graph mean, LDAGM's
epoch count chosen by early stopping on a validation hold-out of the training pairs (never on the test pairs). An
LDAGM width reads the node embeddings the final model cached, so give the --device of the final model's run (cuda on
the server): embeddings trained on another device are other files and other numbers. A VGAE output size trains its own
VGAEs (21 per fold, cache files named masked_vgae_embedding_dim<size>_...).

Outputs in cache/negative_ratio_ablation/<scheme>/: results/<method>/ (scores, as every method of run_ablation.py),
logs/, and dimension_ablation_summary.{csv,md} (summarize_dimension_ablation.py).

On this Mac run one job at a time (the defaults --n-jobs 1 --n-gpu-jobs 1). On the L40S server, as the ratio runs:
    export CONDA_ENVS_DIR="$(conda info --base)/envs" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
    python3 negative_ratio_ablation/run_dimension_ablation.py --python-paths negative_ratio_ablation/python_paths/server.json \\
        --device cuda --n-jobs 24 --n-gpu-jobs 8
A job of our model holds its GPU slot while its pair classifier trains on the CPU, so a larger --n-gpu-jobs keeps more
CPU cores busy (the VGAEs are small); check the GPU memory with nvidia-smi before raising it.
"""
import argparse
import dataclasses
import os
import subprocess
import sys

ABLATION_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ABLATION_DIR)
import method_registry  # noqa: E402
import run_ablation  # noqa: E402
import scheme_layout  # noqa: E402

TEST_NEGATIVE_RATIO = 1
SCHEME_OPTIONS = ["--test-negative-ratio", str(TEST_NEGATIVE_RATIO),
                  "--heuristic-top-rate", str(scheme_layout.REFERENCE_HEURISTIC_TOP_RATE),
                  "--exclude-training-negatives", "--drop-repeated-negatives"]
SCHEME_NAME = scheme_layout.build_scheme_name(TEST_NEGATIVE_RATIO, scheme_layout.REFERENCE_HEURISTIC_TOP_RATE,
                                              is_excluding_training_negatives=True,
                                              is_dropping_repeated_negatives=True)


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--python-paths", required=True,
                        help="json: environment key -> interpreter (python_paths/mac.json, python_paths/server.json)")
    parser.add_argument("--dimensions", nargs="+", default=list(method_registry.FINAL_MODEL_SIZE_BY_DIMENSION),
                        choices=list(method_registry.FINAL_MODEL_SIZE_BY_DIMENSION))
    parser.add_argument("--sizes", default=",".join(str(size) for size in method_registry.DIMENSION_ABLATION_SIZES),
                        help="comma-separated sizes, among " +
                             ",".join(str(size) for size in method_registry.DIMENSION_ABLATION_SIZES))
    parser.add_argument("--splits", nargs="+", default=["all"],
                        help="as run_ablation.py: names, \"all\" or \"completed\"")
    parser.add_argument("--seeds", default="0", help="comma-separated seed indices")
    parser.add_argument("--folds", default="", help="comma-separated fold numbers (1-based); default every fold")
    parser.add_argument("--device", default="cpu", help="cpu, cuda or cuda:<k>: the device of the final model's run")
    parser.add_argument("--n-jobs", type=int, default=1, help="(method, split, fold) jobs at a time")
    parser.add_argument("--n-gpu-jobs", type=int, default=1, help="CUDA jobs at a time")
    parser.add_argument("--old-repo-dir", default="", help="copy of ../ACIIDS2026 (run_ablation.py needs one)")
    parser.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    return parser.parse_args()


def choose_method_names(dimension_names, sizes):
    """cross_fitted_ldagm, then the method of every other requested (dimension, size), in the order asked."""
    method_names = ["cross_fitted_ldagm"]
    for dimension_name in dimension_names:
        for size in sizes:
            method_name = method_registry.build_dimension_ablation_method_name(dimension_name, size)
            if method_name not in method_names:
                method_names.append(method_name)
    return method_names


def check_dimension_ablation_variants():
    """Each size-ablation variant equals the final variant but for its one size (and its description), and the final
    model's sizes in method_registry are config's."""
    sys.path.insert(0, scheme_layout.REPOSITORY_ROOT)
    import config
    assert method_registry.FINAL_MODEL_SIZE_BY_DIMENSION == {"hidden_dim": config.LDAGM_HIDDEN_DIM,
                                                             "node_embedding_dim": config.EMBEDDING_DIM}
    final_variant = config.VARIANTS_BY_TAG[method_registry.FINAL_VARIANT_TAG]
    variant_field_by_dimension = {"hidden_dim": "ldagm_hidden_dim", "node_embedding_dim": "node_embedding_dim"}
    for dimension_name, variant_field in variant_field_by_dimension.items():
        assert getattr(final_variant, variant_field) == method_registry.FINAL_MODEL_SIZE_BY_DIMENSION[dimension_name]
        for size in method_registry.DIMENSION_ABLATION_SIZES:
            method_name = method_registry.build_dimension_ablation_method_name(dimension_name, size)
            variant = config.VARIANTS_BY_TAG[method_registry.OUR_MODEL_VARIANT_TAG_BY_METHOD[method_name]]
            assert variant == dataclasses.replace(final_variant, description=variant.description,
                                                  **{variant_field: size}), method_name


def run_dimension_ablation(arguments):
    sizes = [int(size) for size in arguments.sizes.split(",") if size]
    unknown_sizes = set(sizes) - set(method_registry.DIMENSION_ABLATION_SIZES)
    assert not unknown_sizes, (f"sizes {sorted(unknown_sizes)} have no variant; known: "
                               f"{method_registry.DIMENSION_ABLATION_SIZES}")
    check_dimension_ablation_variants()
    method_names = choose_method_names(arguments.dimensions, sizes)
    ablation_command = ([sys.executable, os.path.join(ABLATION_DIR, "run_ablation.py"),
                         "--python-paths", arguments.python_paths] + SCHEME_OPTIONS +
                        ["--methods"] + method_names + ["--splits"] + arguments.splits +
                        ["--seeds", arguments.seeds, "--device", arguments.device,
                         "--n-jobs", str(arguments.n_jobs), "--n-gpu-jobs", str(arguments.n_gpu_jobs)] +
                        (["--folds", arguments.folds] if arguments.folds else []) +
                        (["--old-repo-dir", arguments.old_repo_dir] if arguments.old_repo_dir else []) +
                        (["--dry-run"] if arguments.dry_run else []))
    print(f"size ablation on {SCHEME_NAME}: {' '.join(method_names)}", flush=True)
    ablation_exit_code = subprocess.call(ablation_command, cwd=scheme_layout.REPOSITORY_ROOT)
    if arguments.dry_run:
        return ablation_exit_code
    python_by_environment, _ = run_ablation.load_interpreters(arguments.python_paths)
    summary_exit_code = subprocess.call(
        [python_by_environment["project"], os.path.join(ABLATION_DIR, "summarize_dimension_ablation.py"),
         SCHEME_NAME], cwd=scheme_layout.REPOSITORY_ROOT)
    return ablation_exit_code or summary_exit_code


if __name__ == "__main__":
    sys.exit(run_dimension_ablation(parse_arguments()))
