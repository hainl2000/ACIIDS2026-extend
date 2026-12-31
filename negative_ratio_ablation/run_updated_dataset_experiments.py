"""Every run the paper needs for its final model (the masked GAE reference, since 2026-12-29) on the six v2026 leaf
splits, one stage after another (standard library only): the main comparison at 1:1 to 1:5, the component ablation at
1:1 and the case study; and, when --parts names them, the paper's comparison at 1:1 on the six random splits, with
two more seeds on the leaf splits and on the six cold-start lncRNA splits. Each stage is one call of run_ablation.py on a clean scheme (test negatives never training
negatives, no repeated negatives, heuristic top rate 0.10), so two stages never run at the same time; inside a stage
the jobs run in parallel as --n-jobs and --n-gpu-jobs allow. A method skips its saved folds (the baselines' runs of
2026-12-29 are kept), so a stopped run resumes when started again. Every method saves the test scores of every fold
(results/<method>/<method>_<split>_seed<k>_fold<k>.npz).

    part        stage                            scheme       splits                     methods
    main        reference_and_baselines_ratio_1  ratio 1      the six but MNDR v2026     our final model
                                                                                         (cross_fitted_ldagm_masked_gae)
                                                                                         and the nine baselines
                mndr_ratio_1                     ratio 1      MNDR v2026 (shortfall      the same
                                                              up to 7%)
                reference_and_baselines_ratio_x  ratio 2..5   the four updated splits    the same (a split that cannot
                                                 (up to 3%)   and Fu                     give 1:x is skipped)
                zhou_ratio_x                     ratio 2..5   Zhou (up to 2%)            the same
    ablation    component_ablation_ratio_1       ratio 1      the six but MNDR v2026     our final model and its 42
                                                                                         component-ablation methods
                component_ablation_mndr_ratio_1  ratio 1      MNDR v2026 (up to 7%)      the same
    random_split
                random_split_ratio_1             ratio 1      the six random splits      our final model and the five
                                                              but MNDR v2026             baselines of the paper's main
                                                                                         table (PAPER_BASELINE_METHOD_
                                                                                         NAMES), --random-split-seeds
                mndr_random_split_ratio_1        ratio 1      MNDR v2026 random (up      the same
                                                              to 7%)
    leaf_split_seeds
                leaf_split_seeds_ratio_1         ratio 1      the six leaf splits but    the same, --leaf-split-seeds
                                                              MNDR v2026
                mndr_leaf_split_seeds_ratio_1    ratio 1      MNDR v2026 (up to 7%)      the same
    cold_start
                cold_start_ratio_1               ratio 1      the six cold-start splits  the same, --cold-start-seeds
                                                              but MNDR v2026
                mndr_cold_start_ratio_1          ratio 1      MNDR v2026 cold-start      the same
                                                              (up to 7%)
    case_study  run_case_study.py on Zhou with the final model (its default variant), seeds 0 to 4
    then: the summaries (run_ablation.py writes each scheme's summary.md; summarize_component_ablation.py the ablation
    tables of the ratio 1 scheme) and the pair predictions of every scheme run (export_pair_predictions.py ->
    cache/pair_predictions/<scheme>_pair_predictions.csv.gz).

Shortfall: at 1:2 to 1:5 a split is kept when no fold's test set lacks more than HIGHER_RATIO_MAX_SHORTFALL_RATE
(3%, the user's choice of 2026-12-29) of its 1:x negatives, so that HGCMLDA-D1 and D2 v2026 (2.3% and 2.6% short at
1:5) are kept; Fu (2.4% short at 1:2) is run with the same rule. Zhou gives every ratio within 2%: it keeps the 2% of
its saved test negatives in stages of its own, so they are never rebuilt (a report written with another limit is
rebuilt, run_ablation.prepare_scheme_split). The 1:1 stages keep the default 2%, except MNDR v2026: the densest dataset
(13.8% of its pairs linked), its worst fold lacks 6.8% of its D and H negatives at 1:1 (MIX stays exactly 1:1, filled
with U), so it has 1:1 stages of its own with MNDR_RATIO_1_MAX_SHORTFALL_RATE (the user's choice of 2026-12-29: keep
MNDR in the main table).

Seeds are seed indices: index k gives every method its own seeds from the base seed 42 (seeds.py and the baselines'
drivers, such as BASE_SEED + fold + 1000 k), so index 0 is the run the paper reports and indices 1 and 2 add two more
(--seeds for main and ablation, default 0; --random-split-seeds, default 0,1,2; --leaf-split-seeds, default 1,2;
--cold-start-seeds, default 0,1,2). The default --parts (main, ablation, case_study) leaves the random_split,
leaf_split_seeds and cold_start parts out.

Random splits (<dataset>_v2026_random, next to each leaf split; not in git): when the random_split part runs, a random
split without index/split_report.json is built first by build_random_splits.py from its leaf split (deterministic),
then the index files of the six are compared with RANDOM_SPLIT_INDEX_DIGEST_PATH (the build of 2026-12-31 on the Mac,
from which the Zhou split equals the old random split file by file): the run stops when one differs, unless
--skip-split-check. A build on another machine can differ in index/negH_fold<k>.npy: the heuristic negatives
take the top candidates in the order of np.argsort, whose order of tied scores depends on the CPU's sort routine (the
server's build of 2027-01-01 differed from the Mac's). The folders built on the Mac are the reference: copy them to
the server (README), as the leaf splits were built on the Mac. They are linked into external/old_repo/our_dataset/ as
the updated leaf splits are. MNDR
v2026 random lacks up to 5.8% of its D and H negatives at 1:1, so it has a stage of its own at
MNDR_RATIO_1_MAX_SHORTFALL_RATE, as MNDR v2026 leaf.

Cold-start splits (<dataset>_v2026_cs, next to each leaf split; not in git): the cold_start part prepares them as the
random_split part prepares the random splits, with build_cold_start_splits.py and COLD_START_SPLIT_INDEX_DIGEST_PATH
(the build of 2027-01-01 on the Mac, from which Fu and Zhou equal the old repo's cold-start splits file by file). Every
pair of a fold's test sets is a pair of a test lncRNA, which has no link in the training graph. MNDR v2026 cold-start
lacks up to 6.0% of its D and H negatives at 1:1 (Fu 1.7%, the others none), so it has a stage of its own at
MNDR_RATIO_1_MAX_SHORTFALL_RATE.

The final model's runs: its settings are those of the masked VGAE reference's variant masked_gae_with_four_chunks run on
2026-12-29, so at 1:1 it reads the same cached node embeddings and gives the same scores; at the higher ratios the
training graphs, and so the node embeddings, are those of 1:1.

Before the first stage the four updated splits are linked into external/old_repo/our_dataset/ (the folder the old
repo's baselines read: HGC-GAN, MMHGAN, LDA-SCGB, GLALDA, the original LDAGM), as build_completed_leaf_splits.py does.
The data folders data/paper_datasets/<dataset>_v2026_leaf/ are in git (commit d372483).

    python3 negative_ratio_ablation/run_updated_dataset_experiments.py --python-paths negative_ratio_ablation/python_paths/server.json
        [--parts main,ablation,case_study | random_split,leaf_split_seeds,cold_start] [--ratios 1,2,3,4,5] [--seeds 0]
        [--random-split-seeds 0,1,2] [--leaf-split-seeds 1,2] [--cold-start-seeds 0,1,2] [--skip-split-check]
        [--case-study-seeds 0,1,2,3,4]
        [--device cpu | cuda] [--n-jobs 1] [--n-gpu-jobs 1] [--cpu-methods ...] [--old-repo-dir DIR] [--dry-run]

On the L40S server, as the earlier runs:
    export CONDA_ENVS_DIR="$(conda info --base)/envs" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
    python3 negative_ratio_ablation/run_updated_dataset_experiments.py --python-paths negative_ratio_ablation/python_paths/server.json \\
        --device cuda --n-jobs 24 --n-gpu-jobs 8
The random splits, the two more seeds on the leaf splits and the cold-start splits (2027-01-01):
    python3 negative_ratio_ablation/run_updated_dataset_experiments.py --python-paths negative_ratio_ablation/python_paths/server.json \\
        --parts random_split,leaf_split_seeds,cold_start --device cuda --n-jobs 24 --n-gpu-jobs 8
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
# the five baselines of the paper's main table (tab:main_results): HGC-GAN, LDAGM, LDA-VGHB, HGCMLDA, GLALDA
PAPER_BASELINE_METHOD_NAMES = ("hgcgan", "ldagm_original", "vghb", "hgcmlda", "glalda")
FU_SPLIT_NAME = scheme_layout.LEAF_SPLIT_NAMES[0]
ZHOU_SPLIT_NAME = scheme_layout.LEAF_SPLIT_NAMES[1]
PART_NAMES = ("main", "ablation", "random_split", "leaf_split_seeds", "cold_start", "case_study")
DEFAULT_PART_NAMES = ("main", "ablation", "case_study")
DEFAULT_RANDOM_SPLIT_SEEDS = "0,1,2"
DEFAULT_LEAF_SPLIT_SEEDS = "1,2"       # seed 0 is the main part's run
DEFAULT_COLD_START_SEEDS = "0,1,2"
HIGHER_RATIO_MAX_SHORTFALL_RATE = 0.03     # 1:2 to 1:5; the 1:1 stages keep scheme_layout.DEFAULT_MAX_SHORTFALL_RATE
MNDR_SPLIT_NAME = "mndr_benchmark_v2026_leaf"
MNDR_RATIO_1_MAX_SHORTFALL_RATE = 0.07     # MNDR v2026 lacks up to 6.8% (leaf) and 5.8% (random) of its D and H at 1:1
MNDR_RANDOM_SPLIT_NAME = "mndr_benchmark_v2026_random"
MNDR_COLD_START_SPLIT_NAME = "mndr_benchmark_v2026_cs"    # lacks up to 6.0% of its D and H negatives at 1:1
RANDOM_SPLIT_INDEX_DIGEST_PATH = os.path.join(ABLATION_DIR, "random_split_index_digests.json")
COLD_START_SPLIT_INDEX_DIGEST_PATH = os.path.join(ABLATION_DIR, "cold_start_split_index_digests.json")
BUILD_RANDOM_SPLITS_PATH = os.path.join(scheme_layout.REPOSITORY_ROOT, "build_random_splits.py")
BUILD_COLD_START_SPLITS_PATH = os.path.join(scheme_layout.REPOSITORY_ROOT, "build_cold_start_splits.py")
CLEAN_SCHEME_OPTIONS = ["--heuristic-top-rate", str(scheme_layout.REFERENCE_HEURISTIC_TOP_RATE),
                        "--exclude-training-negatives", "--drop-repeated-negatives"]


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--python-paths", required=True,
                        help="json: environment key -> interpreter (python_paths/mac.json, python_paths/server.json)")
    parser.add_argument("--parts", default=",".join(DEFAULT_PART_NAMES),
                        help=f"comma-separated parts to run, in this order: {', '.join(PART_NAMES)} (default: "
                             f"{', '.join(DEFAULT_PART_NAMES)})")
    parser.add_argument("--ratios", default="1,2,3,4,5", help="comma-separated test-negative ratios of the main part")
    parser.add_argument("--seeds", default="0", help="comma-separated seed indices (main and ablation parts)")
    parser.add_argument("--random-split-seeds", default=DEFAULT_RANDOM_SPLIT_SEEDS,
                        help="comma-separated seed indices of the random_split part")
    parser.add_argument("--leaf-split-seeds", default=DEFAULT_LEAF_SPLIT_SEEDS,
                        help="comma-separated seed indices of the leaf_split_seeds part")
    parser.add_argument("--cold-start-seeds", default=DEFAULT_COLD_START_SEEDS,
                        help="comma-separated seed indices of the cold_start part")
    parser.add_argument("--skip-split-check", action="store_true",
                        help="run the random_split and cold_start parts even when a split's index files differ from "
                             "random_split_index_digests.json / cold_start_split_index_digests.json")
    parser.add_argument("--case-study-seeds", default="0,1,2,3,4", help="seeds of the case study (run_case_study.py)")
    parser.add_argument("--device", default="cpu", help="cpu, cuda or cuda:<k> (for the CUDA capable methods)")
    parser.add_argument("--cpu-methods", nargs="*", default=[], help="methods kept on the CPU (run_ablation.py)")
    parser.add_argument("--n-jobs", type=int, default=1, help="(method, split, fold) jobs at a time")
    parser.add_argument("--n-gpu-jobs", type=int, default=1, help="CUDA jobs at a time")
    parser.add_argument("--old-repo-dir", default="", help="copy of ../ACIIDS2026 (run_ablation.py needs one)")
    parser.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    return parser.parse_args()


def build_component_ablation_method_names():
    """Every component-ablation method of the final model, in the order of the groups."""
    return [method_registry.build_component_ablation_method_name(suffix)
            for suffixes in method_registry.COMPONENT_ABLATION_SUFFIXES_BY_GROUP.values() for suffix in suffixes]


def build_stages(test_negative_ratios, part_names=DEFAULT_PART_NAMES, seeds="0",
                 random_split_seeds=DEFAULT_RANDOM_SPLIT_SEEDS, leaf_split_seeds=DEFAULT_LEAF_SPLIT_SEEDS,
                 cold_start_seeds=DEFAULT_COLD_START_SEEDS):
    """[(stage name, test-negative ratio, split names, method names, max shortfall rate, seed indices text)] in run
    order: the main part's stages (test_negative_ratios), the ablation part's (1:1), then the random_split,
    leaf_split_seeds and cold_start parts' (1:1), as part_names asks. seeds is the seed text of the main and ablation
    stages."""
    reference_method_name = method_registry.REFERENCE_METHOD_NAME
    main_method_names = [reference_method_name, *BASELINE_METHOD_NAMES]
    paper_method_names = [reference_method_name, *PAPER_BASELINE_METHOD_NAMES]
    splits_without_mndr = [split_name for split_name in scheme_layout.V2026_LEAF_SPLIT_NAMES
                           if split_name != MNDR_SPLIT_NAME]
    stages = []
    if "main" in part_names:
        if 1 in test_negative_ratios:
            stages.append(("reference_and_baselines_ratio_1", 1, splits_without_mndr, main_method_names,
                           scheme_layout.DEFAULT_MAX_SHORTFALL_RATE, seeds))
            stages.append(("mndr_ratio_1", 1, [MNDR_SPLIT_NAME], main_method_names, MNDR_RATIO_1_MAX_SHORTFALL_RATE,
                           seeds))
        for test_negative_ratio in sorted(ratio for ratio in test_negative_ratios if ratio != 1):
            stages.append((f"reference_and_baselines_ratio_{test_negative_ratio}", test_negative_ratio,
                           [*scheme_layout.UPDATED_LEAF_SPLIT_NAMES, FU_SPLIT_NAME], main_method_names,
                           HIGHER_RATIO_MAX_SHORTFALL_RATE, seeds))
            stages.append((f"zhou_ratio_{test_negative_ratio}", test_negative_ratio, [ZHOU_SPLIT_NAME],
                           main_method_names, scheme_layout.DEFAULT_MAX_SHORTFALL_RATE, seeds))
    if "ablation" in part_names:
        ablation_method_names = [reference_method_name, *build_component_ablation_method_names()]
        stages.append(("component_ablation_ratio_1", 1, splits_without_mndr, ablation_method_names,
                       scheme_layout.DEFAULT_MAX_SHORTFALL_RATE, seeds))
        stages.append(("component_ablation_mndr_ratio_1", 1, [MNDR_SPLIT_NAME], ablation_method_names,
                       MNDR_RATIO_1_MAX_SHORTFALL_RATE, seeds))
    if "random_split" in part_names:
        random_split_names_without_mndr = [split_name for split_name in scheme_layout.RANDOM_SPLIT_NAMES
                                           if split_name != MNDR_RANDOM_SPLIT_NAME]
        stages.append(("random_split_ratio_1", 1, random_split_names_without_mndr, paper_method_names,
                       scheme_layout.DEFAULT_MAX_SHORTFALL_RATE, random_split_seeds))
        stages.append(("mndr_random_split_ratio_1", 1, [MNDR_RANDOM_SPLIT_NAME], paper_method_names,
                       MNDR_RATIO_1_MAX_SHORTFALL_RATE, random_split_seeds))
    if "leaf_split_seeds" in part_names:
        stages.append(("leaf_split_seeds_ratio_1", 1, splits_without_mndr, paper_method_names,
                       scheme_layout.DEFAULT_MAX_SHORTFALL_RATE, leaf_split_seeds))
        stages.append(("mndr_leaf_split_seeds_ratio_1", 1, [MNDR_SPLIT_NAME], paper_method_names,
                       MNDR_RATIO_1_MAX_SHORTFALL_RATE, leaf_split_seeds))
    if "cold_start" in part_names:
        cold_start_split_names_without_mndr = [split_name for split_name in scheme_layout.COLD_START_SPLIT_NAMES
                                               if split_name != MNDR_COLD_START_SPLIT_NAME]
        stages.append(("cold_start_ratio_1", 1, cold_start_split_names_without_mndr, paper_method_names,
                       scheme_layout.DEFAULT_MAX_SHORTFALL_RATE, cold_start_seeds))
        stages.append(("mndr_cold_start_ratio_1", 1, [MNDR_COLD_START_SPLIT_NAME], paper_method_names,
                       MNDR_RATIO_1_MAX_SHORTFALL_RATE, cold_start_seeds))
    return stages


def build_clean_scheme_name(test_negative_ratio):
    return scheme_layout.build_scheme_name(test_negative_ratio, scheme_layout.REFERENCE_HEURISTIC_TOP_RATE,
                                           is_excluding_training_negatives=True, is_dropping_repeated_negatives=True)


def link_splits_into_old_repo(split_names):
    """external/old_repo/our_dataset/<split> -> data/<our_dataset | paper_datasets>/<split> for each split."""
    for split_name in split_names:
        split_dir = os.path.join(scheme_layout.find_dataset_dir(split_name), split_name)
        build_completed_leaf_splits.link_split_into_old_repo(split_name, split_dir)


def _is_split_built(split_name):
    """True when a data folder holds the split's index/split_report.json (the split builders write it last)."""
    return any(os.path.exists(os.path.join(dataset_dir, split_name, "index", "split_report.json"))
               for dataset_dir in scheme_layout.DATASET_DIRS)


def prepare_built_splits(split_kind, split_names, builder_path, digest_path, arguments, python_by_environment):
    """Exit code: the split builder (build_random_splits.py or build_cold_start_splits.py) on the splits of split_names
    not built yet, then its check of every split's index files against digest_path (a difference is reported as exit
    0 with --skip-split-check). In a dry run the commands are printed only."""
    missing_split_names = [split_name for split_name in split_names if not _is_split_built(split_name)]
    commands = []
    if missing_split_names:
        commands.append([python_by_environment["project"], builder_path, *missing_split_names])
    commands.append([python_by_environment["project"], builder_path, "--check-index-digests", digest_path])
    print(f"=== {split_kind} splits: {'building ' + str(missing_split_names) + ', then ' if missing_split_names else ''}"
          f"checking their index files", flush=True)
    for command in commands:
        if arguments.dry_run:
            print(f"  [dry run] {' '.join(command)}", flush=True)
            continue
        exit_code = subprocess.call(command, cwd=scheme_layout.REPOSITORY_ROOT)
        if exit_code != 0 and command is commands[-1] and arguments.skip_split_check:
            print(f"  the {split_kind} splits differ from the Mac build: running anyway (--skip-split-check)", flush=True)
            return 0
        if exit_code != 0:
            return exit_code
    return 0


def run_stage(stage, arguments):
    """Exit code of run_ablation.py on one stage."""
    stage_name, test_negative_ratio, split_names, method_names, max_shortfall_rate, seed_text = stage
    print(f"=== {stage_name}: {build_clean_scheme_name(test_negative_ratio)}, splits {split_names}, "
          f"{len(method_names)} methods, shortfall up to {max_shortfall_rate:.0%}, seeds {seed_text}", flush=True)
    ablation_command = ([sys.executable, os.path.join(ABLATION_DIR, "run_ablation.py"),
                         "--python-paths", arguments.python_paths, "--test-negative-ratio", str(test_negative_ratio)]
                        + CLEAN_SCHEME_OPTIONS + ["--max-shortfall-rate", str(max_shortfall_rate),
                                                  "--methods", *method_names, "--splits", *split_names,
                                                  "--seeds", seed_text, "--device", arguments.device,
                                                  "--n-jobs", str(arguments.n_jobs),
                                                  "--n-gpu-jobs", str(arguments.n_gpu_jobs)]
                        + (["--cpu-methods", *arguments.cpu_methods] if arguments.cpu_methods else [])
                        + (["--old-repo-dir", arguments.old_repo_dir] if arguments.old_repo_dir else [])
                        + (["--dry-run"] if arguments.dry_run else []))
    return subprocess.call(ablation_command, cwd=scheme_layout.REPOSITORY_ROOT)


def run_case_study(arguments, python_by_environment):
    """Exit code of run_case_study.py with its defaults (Zhou, four cancers, the final model) on --device."""
    case_study_command = [python_by_environment["project"], os.path.join(scheme_layout.REPOSITORY_ROOT, "run_case_study.py"),
                          "--device", arguments.device, "--seeds", arguments.case_study_seeds]
    print(f"=== case_study: {' '.join(case_study_command[1:])}", flush=True)
    if arguments.dry_run:
        print(f"  [dry run] {' '.join(case_study_command)}", flush=True)
        return 0
    return subprocess.call(case_study_command, cwd=scheme_layout.REPOSITORY_ROOT)


def run_updated_dataset_experiments(arguments):
    part_names = [part_name for part_name in arguments.parts.split(",") if part_name]
    assert set(part_names) <= set(PART_NAMES), f"unknown parts {set(part_names) - set(PART_NAMES)}; known: {PART_NAMES}"
    test_negative_ratios = [int(ratio) for ratio in arguments.ratios.split(",") if ratio]
    stages = build_stages(test_negative_ratios, part_names, arguments.seeds, arguments.random_split_seeds,
                          arguments.leaf_split_seeds, arguments.cold_start_seeds)
    run_component_ablation.check_component_ablation_variants()
    for _, _, split_names, method_names, _, _ in stages:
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
    python_by_environment, _ = run_ablation.load_interpreters(arguments.python_paths)
    built_split_parts = [("random_split", "random", scheme_layout.RANDOM_SPLIT_NAMES, BUILD_RANDOM_SPLITS_PATH,
                          RANDOM_SPLIT_INDEX_DIGEST_PATH),
                         ("cold_start", "cold-start", scheme_layout.COLD_START_SPLIT_NAMES, BUILD_COLD_START_SPLITS_PATH,
                          COLD_START_SPLIT_INDEX_DIGEST_PATH)]
    linked_split_names = list(scheme_layout.UPDATED_LEAF_SPLIT_NAMES)
    for part_name, split_kind, split_names, builder_path, digest_path in built_split_parts:
        if part_name not in part_names:
            continue
        if prepare_built_splits(split_kind, split_names, builder_path, digest_path, arguments,
                                python_by_environment) != 0:
            print(f"STOPPED: the {split_kind} splits could not be built, or their index files differ from "
                  f"{digest_path} (see above). A build on another machine can differ in its heuristic negatives "
                  f"(index/negH_fold<k>.npy, ties of np.argsort): copy the split folders built on the Mac instead "
                  f"(negative_ratio_ablation/README.md); --skip-split-check runs anyway", flush=True)
            return 2
        linked_split_names += split_names
    if not arguments.dry_run:
        link_splits_into_old_repo(linked_split_names)
    failed_stages = [stage[0] for stage in stages if run_stage(stage, arguments) != 0]
    if "case_study" in part_names and run_case_study(arguments, python_by_environment) != 0:
        failed_stages.append("case_study")
    if arguments.dry_run:
        return 1 if failed_stages else 0
    scheme_names = sorted({build_clean_scheme_name(stage[1]) for stage in stages})
    if "ablation" in part_names:
        if subprocess.call([python_by_environment["project"], os.path.join(ABLATION_DIR, "summarize_component_ablation.py"),
                            build_clean_scheme_name(1)], cwd=scheme_layout.REPOSITORY_ROOT) != 0:
            failed_stages.append("summarize_component_ablation")
    if scheme_names and subprocess.call([python_by_environment["project"],
                                         os.path.join(ABLATION_DIR, "export_pair_predictions.py"), *scheme_names],
                                        cwd=scheme_layout.REPOSITORY_ROOT) != 0:
        failed_stages.append("export_pair_predictions")
    print(f"finished; failed: {', '.join(failed_stages) if failed_stages else 'none'}", flush=True)
    return 1 if failed_stages else 0


if __name__ == "__main__":
    sys.exit(run_updated_dataset_experiments(parse_arguments()))
