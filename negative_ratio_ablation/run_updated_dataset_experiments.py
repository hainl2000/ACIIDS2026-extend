"""Every run the paper needs on the v2026 updates of the four published datasets, one stage after another (standard
library only). Each stage is one call of run_ablation.py on a clean scheme (test negatives never training negatives,
no repeated negatives, heuristic top rate 0.10), so two stages never run at the same time; inside a stage the jobs run
in parallel as --n-jobs and --n-gpu-jobs allow. A method skips its saved folds, so a stopped run resumes when started
again. Every method saves the test scores of every fold (results/<method>/<method>_<split>_seed<k>_fold<k>.npz).

    stage                            scheme       splits                        methods
    reference_and_baselines_ratio_1  ratio 1      the updated splits but MNDR  our reference model
                                                                                (cross_fitted_ldagm_hidden_dim_64), the
                                                                                nine baselines, UPDATED_SPLIT_VARIANT_SUFFIXES
    mndr_ratio_1                     ratio 1      MNDR v2026 (shortfall up to   as reference_and_baselines_ratio_1
                                                  7%)
    new_variants_on_fu_and_zhou      ratio 1      Fu and Zhou (already v2026)   our reference model (saved: ends at
                                                                                once) and NEW_VARIANT_SUFFIXES
    reference_and_baselines_ratio_x  ratio 2..5   the four updated splits      our reference model and the nine
                                     (shortfall   and Fu                        baselines (a split that cannot give
                                     up to 3%)                                  1:x is skipped)
    then: the summaries (run_ablation.py writes each scheme's summary.md; summarize_component_ablation.py the ablation
    tables of the ratio 1 scheme) and the pair predictions of every scheme run (export_pair_predictions.py ->
    cache/pair_predictions/<scheme>_pair_predictions.csv.gz).

Shortfall: at 1:2 to 1:5 a split is kept when no fold's test set lacks more than HIGHER_RATIO_MAX_SHORTFALL_RATE
(3%, the user's choice of 2026-12-29) of its 1:x negatives, so that HGCMLDA-D1 and D2 v2026 (2.3% and 2.6% short at
1:5) are kept; Fu (2.4% short at 1:2) is run with the same rule, so every dataset of the ratio table follows it. Zhou
gives every ratio within 2% and keeps its saved runs. The 1:1 stages keep the default 2%, so the 1:1 test negatives
that the saved runs use are never rebuilt (every split gives 1:1 within 2%), except MNDR v2026: the densest dataset
(13.8% of its pairs linked), its worst fold lacks 6.8% of its D and H negatives at 1:1 (MIX stays exactly 1:1, filled
with U), so it has its own 1:1 stage with MNDR_RATIO_1_MAX_SHORTFALL_RATE (the user's choice of 2026-12-29: keep MNDR
in the main table). Only that split is run in that stage, so no other split's test negatives are rebuilt.

The ablation variants (config.COMPONENT_ABLATION_CHANGES_BY_SUFFIX): without_cross_fitting and
without_degree_matched_training_negatives are the two rows of the paper's ablation table (the second was so far only
at LDAGM width 50); masked_gae_with_four_chunks is the masked GAE (no variational part) with 4 chunks per scenario.

Before the first stage the four updated splits are linked into external/old_repo/our_dataset/ (the folder the old
repo's baselines read: HGC-GAN, MMHGAN, LDA-SCGB, GLALDA, the original LDAGM), as build_completed_leaf_splits.py does.
The data folders data/paper_datasets/<dataset>_v2026_leaf/ are not in git: copy them to the server first.

    python3 negative_ratio_ablation/run_updated_dataset_experiments.py --python-paths negative_ratio_ablation/python_paths/server.json
        [--ratios 1,2,3,4,5] [--seeds 0] [--device cpu | cuda] [--n-jobs 1] [--n-gpu-jobs 1] [--cpu-methods ...]
        [--old-repo-dir DIR] [--dry-run]

On the L40S server, as the earlier runs:
    export CONDA_ENVS_DIR="$(conda info --base)/envs" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
    python3 negative_ratio_ablation/run_updated_dataset_experiments.py --python-paths negative_ratio_ablation/python_paths/server.json \\
        --device cuda --n-jobs 24 --n-gpu-jobs 8
"""
import argparse
import os
import subprocess
import sys

ABLATION_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ABLATION_DIR)
import build_completed_leaf_splits  # noqa: E402
import method_registry  # noqa: E402
import run_ablation  # noqa: E402
import run_component_ablation  # noqa: E402
import scheme_layout  # noqa: E402

BASELINE_METHOD_NAMES = ("hgcgan", "mmhgan", "ldascgb", "gchirflda", "garb", "vghb", "hgcmlda", "ldagm_original",
                         "glalda")
UPDATED_SPLIT_VARIANT_SUFFIXES = ("without_cross_fitting", "without_degree_matched_training_negatives",
                                  "masked_gae_with_four_chunks")
NEW_VARIANT_SUFFIXES = ("without_degree_matched_training_negatives", "masked_gae_with_four_chunks")
OUR_V2026_SPLIT_NAMES = scheme_layout.LEAF_SPLIT_NAMES[:2]       # Fu and Zhou, already at their v2026 version
FU_SPLIT_NAME = scheme_layout.LEAF_SPLIT_NAMES[0]
HIGHER_RATIO_MAX_SHORTFALL_RATE = 0.03     # 1:2 to 1:5; the 1:1 stages keep scheme_layout.DEFAULT_MAX_SHORTFALL_RATE
MNDR_SPLIT_NAME = "mndr_benchmark_v2026_leaf"
MNDR_RATIO_1_MAX_SHORTFALL_RATE = 0.07     # MNDR v2026 lacks up to 6.8% of its D and H negatives at 1:1
CLEAN_SCHEME_OPTIONS = ["--heuristic-top-rate", str(scheme_layout.REFERENCE_HEURISTIC_TOP_RATE),
                        "--exclude-training-negatives", "--drop-repeated-negatives"]


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--python-paths", required=True,
                        help="json: environment key -> interpreter (python_paths/mac.json, python_paths/server.json)")
    parser.add_argument("--ratios", default="1,2,3,4,5", help="comma-separated test-negative ratios to run")
    parser.add_argument("--seeds", default="0", help="comma-separated seed indices")
    parser.add_argument("--device", default="cpu", help="cpu, cuda or cuda:<k> (for the CUDA capable methods)")
    parser.add_argument("--cpu-methods", nargs="*", default=[], help="methods kept on the CPU (run_ablation.py)")
    parser.add_argument("--n-jobs", type=int, default=1, help="(method, split, fold) jobs at a time")
    parser.add_argument("--n-gpu-jobs", type=int, default=1, help="CUDA jobs at a time")
    parser.add_argument("--old-repo-dir", default="", help="copy of ../ACIIDS2026 (run_ablation.py needs one)")
    parser.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    return parser.parse_args()


def build_variant_method_names(suffixes):
    return [method_registry.build_component_ablation_method_name(suffix) for suffix in suffixes]


def build_stages(test_negative_ratios):
    """[(stage name, test-negative ratio, split names, method names, max shortfall rate)] in run order."""
    reference_method_name = method_registry.REFERENCE_METHOD_NAME
    stages = []
    if 1 in test_negative_ratios:
        ratio_1_method_names = [reference_method_name, *BASELINE_METHOD_NAMES,
                                *build_variant_method_names(UPDATED_SPLIT_VARIANT_SUFFIXES)]
        stages.append(("reference_and_baselines_ratio_1", 1,
                       [split_name for split_name in scheme_layout.UPDATED_LEAF_SPLIT_NAMES if split_name != MNDR_SPLIT_NAME],
                       ratio_1_method_names, scheme_layout.DEFAULT_MAX_SHORTFALL_RATE))
        stages.append(("mndr_ratio_1", 1, [MNDR_SPLIT_NAME], ratio_1_method_names, MNDR_RATIO_1_MAX_SHORTFALL_RATE))
        stages.append(("new_variants_on_fu_and_zhou", 1, list(OUR_V2026_SPLIT_NAMES),
                       [reference_method_name, *build_variant_method_names(NEW_VARIANT_SUFFIXES)],
                       scheme_layout.DEFAULT_MAX_SHORTFALL_RATE))
    for test_negative_ratio in sorted(ratio for ratio in test_negative_ratios if ratio != 1):
        stages.append((f"reference_and_baselines_ratio_{test_negative_ratio}", test_negative_ratio,
                       [*scheme_layout.UPDATED_LEAF_SPLIT_NAMES, FU_SPLIT_NAME],
                       [reference_method_name, *BASELINE_METHOD_NAMES], HIGHER_RATIO_MAX_SHORTFALL_RATE))
    return stages


def build_clean_scheme_name(test_negative_ratio):
    return scheme_layout.build_scheme_name(test_negative_ratio, scheme_layout.REFERENCE_HEURISTIC_TOP_RATE,
                                           is_excluding_training_negatives=True, is_dropping_repeated_negatives=True)


def link_updated_splits_into_old_repo():
    """external/old_repo/our_dataset/<split> -> data/paper_datasets/<split> for the four updated splits."""
    for split_name in scheme_layout.UPDATED_LEAF_SPLIT_NAMES:
        split_dir = os.path.join(scheme_layout.find_dataset_dir(split_name), split_name)
        build_completed_leaf_splits.link_split_into_old_repo(split_name, split_dir)


def run_stage(stage, arguments):
    """Exit code of run_ablation.py on one stage."""
    stage_name, test_negative_ratio, split_names, method_names, max_shortfall_rate = stage
    print(f"=== {stage_name}: {build_clean_scheme_name(test_negative_ratio)}, splits {split_names}, "
          f"{len(method_names)} methods, shortfall up to {max_shortfall_rate:.0%}", flush=True)
    ablation_command = ([sys.executable, os.path.join(ABLATION_DIR, "run_ablation.py"),
                         "--python-paths", arguments.python_paths, "--test-negative-ratio", str(test_negative_ratio)]
                        + CLEAN_SCHEME_OPTIONS + ["--max-shortfall-rate", str(max_shortfall_rate),
                                                  "--methods", *method_names, "--splits", *split_names,
                                                  "--seeds", arguments.seeds, "--device", arguments.device,
                                                  "--n-jobs", str(arguments.n_jobs),
                                                  "--n-gpu-jobs", str(arguments.n_gpu_jobs)]
                        + (["--cpu-methods", *arguments.cpu_methods] if arguments.cpu_methods else [])
                        + (["--old-repo-dir", arguments.old_repo_dir] if arguments.old_repo_dir else [])
                        + (["--dry-run"] if arguments.dry_run else []))
    return subprocess.call(ablation_command, cwd=scheme_layout.REPOSITORY_ROOT)


def run_updated_dataset_experiments(arguments):
    test_negative_ratios = [int(ratio) for ratio in arguments.ratios.split(",") if ratio]
    stages = build_stages(test_negative_ratios)
    run_component_ablation.check_component_ablation_variants()
    for _, _, split_names, method_names, _ in stages:
        run_component_ablation.check_file_name_lengths(
            [method_name for method_name in method_names if method_name in method_registry.OUR_MODEL_VARIANT_TAG_BY_METHOD],
            split_names)
    missing_splits = [split_name for split_name in scheme_layout.UPDATED_LEAF_SPLIT_NAMES
                      if not any(os.path.isdir(os.path.join(dataset_dir, split_name, "index"))
                                 for dataset_dir in scheme_layout.DATASET_DIRS)]
    if missing_splits:
        print(f"STOPPED: no index/ folder for {missing_splits}: copy data/paper_datasets/<dataset>_v2026_leaf/ here "
              f"(built by published_baselines/build_updated_paper_datasets.py)", flush=True)
        return 2
    if not arguments.dry_run:
        link_updated_splits_into_old_repo()
    failed_stages = [stage[0] for stage in stages if run_stage(stage, arguments) != 0]
    if arguments.dry_run:
        return 1 if failed_stages else 0
    python_by_environment, _ = run_ablation.load_interpreters(arguments.python_paths)
    scheme_names = sorted({build_clean_scheme_name(stage[1]) for stage in stages})
    if 1 in test_negative_ratios:
        if subprocess.call([python_by_environment["project"], os.path.join(ABLATION_DIR, "summarize_component_ablation.py"),
                            build_clean_scheme_name(1)], cwd=scheme_layout.REPOSITORY_ROOT) != 0:
            failed_stages.append("summarize_component_ablation")
    if subprocess.call([python_by_environment["project"], os.path.join(ABLATION_DIR, "export_pair_predictions.py"),
                        *scheme_names], cwd=scheme_layout.REPOSITORY_ROOT) != 0:
        failed_stages.append("export_pair_predictions")
    print(f"finished; failed: {', '.join(failed_stages) if failed_stages else 'none'}", flush=True)
    return 1 if failed_stages else 0


if __name__ == "__main__":
    sys.exit(run_updated_dataset_experiments(parse_arguments()))
