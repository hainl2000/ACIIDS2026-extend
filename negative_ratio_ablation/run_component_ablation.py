"""Component ablation of our model on the six leaf splits, 1:1 clean test negatives (standard library only).

The reference model is the final model with early stopping at LDAGM width 64, its masked VGAE output size kept at 128
(method_registry.REFERENCE_METHOD_NAME = cross_fitted_ldagm_hidden_dim_64 of the size ablation,
config.REFERENCE_VARIANT_TAG). Each ablation method changes one setting of it (config.COMPONENT_ABLATION_CHANGES_BY_SUFFIX),
in nine groups (method_registry.COMPONENT_ABLATION_SUFFIXES_BY_GROUP):
    cross_fitting        without cross-fitting (every training pair reads graph 0, where its own link is present); the
                         test pairs reading graph 0's node embeddings instead of the chunk-graph mean
    chunking_scenarios   without each of the four chunking scenarios; the four with equal weights instead of the
                         weights from rho and s; each scenario alone
    pair_features        without the node embeddings; without the scores; without each of the 3 scores; with the two
                         miRNA scores added back
    number_of_chunks     2 and 4 chunks per scenario (reference: 5)
    mask_edge_rate       masked VGAE hiding 10, 20, 30, 40% of the association edges every epoch (reference: 50%)
    mask_row_rate        masked VGAE hiding the lncRNA-disease rows of 20, 30, 40, 50% of the lncRNAs (reference: 10%)
    vgae_encoder         masked VGAE with the two-layer GCN of Kipf and Welling, and with a two-layer relational GCN,
                         in place of its MLP encoder (one hidden layer each, config.VGAE_ENCODERS)
    training_negatives   the pair classifier trained 1:1 on the uniform training negatives only (as the baselines)
    node_embedding_objective  the masked GAE (no variational part) with 4 chunks per scenario

    python3 negative_ratio_ablation/run_component_ablation.py --python-paths negative_ratio_ablation/python_paths/server.json
        [--groups cross_fitting chunking_scenarios ...] [--splits all | <split> ...] [--seeds 0] [--folds 1,2]
        [--device cpu | cuda] [--n-jobs 1] [--n-gpu-jobs 1] [--old-repo-dir DIR] [--dry-run]

It runs run_ablation.py on the scheme ratio_1_heuristic_top_10_without_training_negatives_without_repeated_negatives
(the 1:1 scheme of the ratio and size ablations, so every method is scored on the same test pairs) with the reference
model and the methods of the requested groups, then summarize_component_ablation.py. A method skips its saved folds, so
a stopped run resumes when started again. Every ablation job waits for the reference model's job on the same fold.

Node embeddings: the reference model's scores are those the size ablation saved (its folds are kept), and it reads the
final model's cached masked VGAEs (size 128), so give the --device of those runs (cuda on the server): embeddings
trained on another device are other files and other numbers. The groups cross_fitting, chunking_scenarios and
pair_features read the same embeddings (the chunk graphs do not depend on the scenario weights). The groups number_of_chunks (other chunk
graphs), mask_edge_rate, mask_row_rate (other masks, in the cache file names), vgae_encoder (another encoder, in the
cache file names) and node_embedding_objective (masked GAE, 4 chunks) train their own: 21 VGAEs per fold for a mask rate
or an encoder, 9 for 2 chunks, 17 for 4. training_negatives reads the reference model's embeddings.

Outputs in cache/negative_ratio_ablation/<scheme>/: results/<method>/ (scores, as every method of run_ablation.py),
logs/, and component_ablation_summary.{csv,md} (summarize_component_ablation.py).

On this Mac run one job at a time (the defaults --n-jobs 1 --n-gpu-jobs 1). On the L40S server, as the size ablation:
    export CONDA_ENVS_DIR="$(conda info --base)/envs" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
    python3 negative_ratio_ablation/run_component_ablation.py --python-paths negative_ratio_ablation/python_paths/server.json \\
        --device cuda --n-jobs 24 --n-gpu-jobs 8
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
import run_dimension_ablation  # noqa: E402
import scheme_layout  # noqa: E402

SCHEME_NAME = run_dimension_ablation.SCHEME_NAME
MAX_FILE_NAME_LENGTH = 240   # below the 255 bytes of Linux file names, with room for a ".<pid>.partial" suffix


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--python-paths", required=True,
                        help="json: environment key -> interpreter (python_paths/mac.json, python_paths/server.json)")
    parser.add_argument("--groups", nargs="+", default=list(method_registry.COMPONENT_ABLATION_SUFFIXES_BY_GROUP),
                        choices=list(method_registry.COMPONENT_ABLATION_SUFFIXES_BY_GROUP))
    parser.add_argument("--splits", nargs="+", default=["all"],
                        help="as run_ablation.py: names, \"all\" or \"completed\"")
    parser.add_argument("--seeds", default="0", help="comma-separated seed indices")
    parser.add_argument("--folds", default="", help="comma-separated fold numbers (1-based); default every fold")
    parser.add_argument("--device", default="cpu", help="cpu, cuda or cuda:<k>: the device of the size ablation's run")
    parser.add_argument("--n-jobs", type=int, default=1, help="(method, split, fold) jobs at a time")
    parser.add_argument("--n-gpu-jobs", type=int, default=1, help="CUDA jobs at a time")
    parser.add_argument("--old-repo-dir", default="", help="copy of ../ACIIDS2026 (run_ablation.py needs one)")
    parser.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    return parser.parse_args()


def choose_method_names(group_names):
    """The reference model, then the methods of the requested groups, in the order of the groups."""
    return [method_registry.REFERENCE_METHOD_NAME] + [
        method_registry.build_component_ablation_method_name(suffix)
        for group_name in group_names for suffix in method_registry.COMPONENT_ABLATION_SUFFIXES_BY_GROUP[group_name]]


def check_component_ablation_variants():
    """The reference variant and the ablation suffixes of method_registry are config's, and each ablation variant is
    the reference variant with only its config.COMPONENT_ABLATION_CHANGES_BY_SUFFIX changes."""
    sys.path.insert(0, scheme_layout.REPOSITORY_ROOT)
    import config
    assert method_registry.REFERENCE_VARIANT_TAG == config.REFERENCE_VARIANT_TAG
    registry_suffixes = [suffix for suffixes in method_registry.COMPONENT_ABLATION_SUFFIXES_BY_GROUP.values()
                         for suffix in suffixes]
    assert sorted(registry_suffixes) == sorted(config.COMPONENT_ABLATION_CHANGES_BY_SUFFIX), \
        "method_registry.COMPONENT_ABLATION_SUFFIXES_BY_GROUP and config.COMPONENT_ABLATION_CHANGES_BY_SUFFIX differ"
    reference_variant = config.VARIANTS_BY_TAG[config.REFERENCE_VARIANT_TAG]
    for suffix, changes in config.COMPONENT_ABLATION_CHANGES_BY_SUFFIX.items():
        method_name = method_registry.build_component_ablation_method_name(suffix)
        variant = config.VARIANTS_BY_TAG[method_registry.OUR_MODEL_VARIANT_TAG_BY_METHOD[method_name]]
        assert variant == dataclasses.replace(reference_variant, description=variant.description, **changes), suffix


def check_file_name_lengths(method_names, split_names):
    """Every file name a method writes (its run_fold result in <method>_runs/, as run_our_model.py names it, and its
    score files) stays below MAX_FILE_NAME_LENGTH characters."""
    for method_name in method_names:
        variant_tag = method_registry.OUR_MODEL_VARIANT_TAG_BY_METHOD[method_name]
        for split_name in split_names:
            for file_name in (f"cross_fitted_ldagm_{variant_tag}_{split_name}_seed0_fold1_cuda.npz",
                              f"{method_name}_{split_name}_seed0_fold1.json", f"{method_name}_runs"):
                assert len(file_name) <= MAX_FILE_NAME_LENGTH, f"file name too long ({len(file_name)}): {file_name}"


def run_component_ablation(arguments):
    check_component_ablation_variants()
    method_names = choose_method_names(arguments.groups)
    check_file_name_lengths(method_names, scheme_layout.choose_split_names(arguments.splits))
    ablation_command = ([sys.executable, os.path.join(ABLATION_DIR, "run_ablation.py"),
                         "--python-paths", arguments.python_paths] + run_dimension_ablation.SCHEME_OPTIONS +
                        ["--methods"] + method_names + ["--splits"] + arguments.splits +
                        ["--seeds", arguments.seeds, "--device", arguments.device,
                         "--n-jobs", str(arguments.n_jobs), "--n-gpu-jobs", str(arguments.n_gpu_jobs)] +
                        (["--folds", arguments.folds] if arguments.folds else []) +
                        (["--old-repo-dir", arguments.old_repo_dir] if arguments.old_repo_dir else []) +
                        (["--dry-run"] if arguments.dry_run else []))
    print(f"component ablation on {SCHEME_NAME}: {len(method_names)} methods ({', '.join(arguments.groups)})",
          flush=True)
    ablation_exit_code = subprocess.call(ablation_command, cwd=scheme_layout.REPOSITORY_ROOT)
    if arguments.dry_run:
        return ablation_exit_code
    python_by_environment, _ = run_ablation.load_interpreters(arguments.python_paths)
    summary_exit_code = subprocess.call(
        [python_by_environment["project"], os.path.join(ABLATION_DIR, "summarize_component_ablation.py"),
         SCHEME_NAME], cwd=scheme_layout.REPOSITORY_ROOT)
    return ablation_exit_code or summary_exit_code


if __name__ == "__main__":
    sys.exit(run_component_ablation(parse_arguments()))
