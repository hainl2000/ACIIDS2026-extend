"""Run the baselines and our model on test-negative schemes: 1:x negatives per test positive and a chosen heuristic
top rate, every method scored on the same pairs, every test score saved (standard library only).

    python negative_ratio_ablation/run_ablation.py --python-paths negative_ratio_ablation/python_paths/server.json
        [--test-negative-ratio 5] [--heuristic-top-rate 0.10] [--exclude-training-negatives] [--drop-repeated-negatives]
        [--max-shortfall-rate 0.02]
        [--methods all | <method> ...] [--splits all | <split> ...] [--seeds 0] [--folds 1,2]
        [--device cpu | cuda | cuda:<k>] [--cpu-methods <method> ...] [--n-jobs 1] [--n-gpu-jobs 1]
        [--old-repo-dir DIR] [--dry-run]

For each split, the scheme's test negatives and fold inputs are built first (test_negative_schemes.py, skipped when
they exist and were built with the same --max-shortfall-rate). A split that cannot give the scheme's 1:x test sets (a
fold's test set lacks more than --max-shortfall-rate of its negatives) is skipped and reported: no method runs on it,
and the run goes on with the other splits. Then one job per (method, split) runs that method's commands one after another (method_registry.py),
--n-jobs jobs at a time; a job of a CUDA capable method on a CUDA --device holds one of --n-gpu-jobs GPU slots. A
method skips the folds whose scores are saved, so a stopped run resumes where it stopped. At the end
summarize_ablation.py writes the scheme's tables.

Outputs (scheme_layout.py): cache/negative_ratio_ablation/<scheme>/
    results/<method>/<method>_<split>_seed<k>_fold<k>.npz    <test set>_scores, <test set>_labels  (for ROC / PR plots)
                                                     .json   AUC / AUPR of those scores, run details
    logs/<method>_<split>_seed<k>.log                        each command's output, exit code and duration
    logs/run_<time>.log                                      the run: settings, jobs, durations, failures
    summary.csv, summary.md                                  fold-mean AUC / AUPR of every method, split and test set

Methods: cross_fitted_ldagm (ours), hgcmlda, vghb, garb, gchirflda, hgcgan, mmhgan, ldascgb, glalda, ldagm_original.
On this Mac (no NVIDIA GPU) run with --n-jobs 1 (one model at a time); on a server, --n-jobs up to the number of CPU
cores divided by about 2, --device cuda for the methods that can use it (cross_fitted_ldagm, hgcmlda, glalda).
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

ABLATION_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ABLATION_DIR)
import method_registry  # noqa: E402
import scheme_layout  # noqa: E402

DEFAULT_OLD_REPO_DIRS = (os.path.join(ABLATION_DIR, "external", "old_repo"),
                         os.path.join(scheme_layout.REPOSITORY_ROOT, "..", "ACIIDS2026"))
COMMAND_NOT_STARTED_EXIT_CODE = 127   # exit code recorded for a command that could not be started
ENVIRONMENT_VARIABLES_SHOWN_IN_LOGS = ("ACIIDS_DATASET_DIR", "ACIIDS_TEST_NEGATIVE_DIR", "ACIIDS_FOLD_INPUT_DIR",
                                       "ACIIDS_RESULT_CACHE_DIR", "ACIIDS_OLD_REPO_RUN_DIR", "ACIIDS_OLD_REPO_DIR",
                                       "ACIIDS_BASELINE_DEVICE", "BASELINE_N_THREADS", "OMP_NUM_THREADS")


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--python-paths", required=True,
                        help="json: environment key -> interpreter (python_paths/mac.json, python_paths/server.json)")
    parser.add_argument("--test-negative-ratio", type=int, default=scheme_layout.REFERENCE_TEST_NEGATIVE_RATIO)
    parser.add_argument("--heuristic-top-rate", type=float, default=scheme_layout.REFERENCE_HEURISTIC_TOP_RATE)
    parser.add_argument("--exclude-training-negatives", action="store_true",
                        help="no test negative is a training negative (test_negative_schemes.py)")
    parser.add_argument("--drop-repeated-negatives", action="store_true",
                        help="each test set keeps a negative pair once (test_negative_schemes.py)")
    parser.add_argument("--max-shortfall-rate", type=float, default=scheme_layout.DEFAULT_MAX_SHORTFALL_RATE,
                        help="skip a split when a fold's test set lacks more than this rate of its negatives")
    parser.add_argument("--methods", nargs="+", default=["all"])
    parser.add_argument("--splits", nargs="+", default=["all"])
    parser.add_argument("--seeds", default="0", help="comma-separated seed indices")
    parser.add_argument("--folds", default="", help="comma-separated fold numbers (1-based); default every fold")
    parser.add_argument("--device", default="cpu", help="cpu, cuda or cuda:<k> (for the CUDA capable methods)")
    parser.add_argument("--cpu-methods", nargs="*", default=[],
                        help="methods kept on the CPU even with a CUDA --device (e.g. hgcmlda, if its CUDA path fails)")
    parser.add_argument("--n-jobs", type=int, default=1, help="(method, split) jobs at a time")
    parser.add_argument("--n-gpu-jobs", type=int, default=1, help="CUDA jobs at a time")
    parser.add_argument("--old-repo-dir", default="", help="copy of ../ACIIDS2026 (default: external/old_repo, then "
                                                           "../ACIIDS2026)")
    parser.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    return parser.parse_args()


def load_interpreters(python_paths_path):
    """({environment key: interpreter path}, {environment key: extra environment variables}) of a python_paths json:
    each key maps to a path, or to {"python": path, "environment": {name: value}}; $VARIABLES and ~ are expanded."""
    with open(python_paths_path) as python_paths_file:
        entries_by_key = json.load(python_paths_file)
    python_by_environment, environment_by_key = {}, {}
    for environment_key, entry in entries_by_key.items():
        if environment_key.startswith("_"):
            continue
        entry = entry if isinstance(entry, dict) else {"python": entry}
        python_by_environment[environment_key] = os.path.expanduser(os.path.expandvars(entry["python"]))
        environment_by_key[environment_key] = {name: os.path.expanduser(os.path.expandvars(value))
                                               for name, value in entry.get("environment", {}).items()}
    return python_by_environment, environment_by_key


def choose_old_repo_dir(requested_dir):
    for candidate_dir in ((requested_dir,) if requested_dir else DEFAULT_OLD_REPO_DIRS):
        if os.path.isfile(os.path.join(candidate_dir, "data.py")):
            return os.path.abspath(candidate_dir)
    raise FileNotFoundError("no copy of the old repo (data.py) in " + ", ".join(
        (requested_dir,) if requested_dir else DEFAULT_OLD_REPO_DIRS) + ": run prepare_external_code.py or set "
        "--old-repo-dir")


class RunLog:
    """Thread-safe log of the run, printed and appended to logs/run_<time>.log."""

    def __init__(self, log_path):
        self.log_path = log_path
        self.lock = threading.Lock()
        os.makedirs(os.path.dirname(log_path), exist_ok=True)

    def write(self, message):
        line = f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {message}"
        with self.lock:
            print(line, flush=True)
            with open(self.log_path, "a") as log_file:
                log_file.write(line + "\n")


def run_command(command, python_by_environment, environment_by_key, base_environment, scheme_name, log_path,
                run_log, is_dry_run):
    """Run one MethodCommand from the repository root, its output appended to log_path; returns the exit code."""
    if command.is_split_setup and command.setup_done_path and os.path.exists(command.setup_done_path):
        run_log.write(f"  skip (done): {' '.join(command.arguments)}")
        return 0
    interpreter = python_by_environment[command.environment_key]
    arguments = [interpreter] + [argument.replace("{scheme}", scheme_name) for argument in command.arguments]
    command_environment = {**base_environment, **environment_by_key.get(command.environment_key, {}),
                           **command.environment}
    shown_environment = " ".join(f"{name}={command_environment[name]}" for name in ENVIRONMENT_VARIABLES_SHOWN_IN_LOGS
                                 if name in command_environment)
    if is_dry_run:
        run_log.write(f"  [dry run] {' '.join(arguments)}")
        return 0
    start_time = time.time()
    with open(log_path, "a") as command_log:
        command_log.write(f"\n=== {datetime.datetime.now():%Y-%m-%d %H:%M:%S} {' '.join(arguments)}\n"
                          f"=== {shown_environment}\n")
        command_log.flush()
        try:
            exit_code = subprocess.call(arguments, cwd=scheme_layout.REPOSITORY_ROOT, env=command_environment,
                                        stdout=command_log, stderr=subprocess.STDOUT)
        except OSError as error:   # e.g. an interpreter that does not exist: this job fails, the run goes on
            command_log.write(f"=== could not start: {error}\n")
            exit_code = COMMAND_NOT_STARTED_EXIT_CODE
        command_log.write(f"=== exit {exit_code} after {time.time() - start_time:.0f} s\n")
    return exit_code


def describe_skipped_split(scheme_name, split_name):
    split_report = scheme_layout.load_test_negative_report(scheme_name, split_name) or {}
    return (f"SKIPPED {split_name}: a fold's test set lacks {split_report.get('max_fold_shortfall_rate', float('nan')):.2%}"
            f" of its negatives, more than the {split_report.get('max_shortfall_rate', float('nan')):.2%} allowed "
            f"(--max-shortfall-rate); see {scheme_layout.build_test_negative_dir(scheme_name)}/{split_name}_report.json")


def prepare_scheme_split(split_name, arguments, python_by_environment, scheme_name, run_log):
    """Build the scheme's test negatives and fold inputs of the split unless they exist and were built with the same
    --max-shortfall-rate. Returns "prepared", "skipped" (the split cannot give the scheme's test sets) or "failed"."""
    fold_input_dir = scheme_layout.build_fold_input_dir(scheme_name)
    split_report = scheme_layout.load_test_negative_report(scheme_name, split_name)
    if split_report is not None and abs(split_report.get("max_shortfall_rate", -1.0) -
                                        arguments.max_shortfall_rate) < 1e-12:
        if split_report["is_skipped"]:
            run_log.write(describe_skipped_split(scheme_name, split_name))
            return "skipped"
        if all(os.path.exists(os.path.join(fold_input_dir, f"{split_name}_fold{fold_number}.npz"))
               for fold_number in range(1, 6)):
            return "prepared"
    command_arguments = [python_by_environment["project"], os.path.join(ABLATION_DIR, "test_negative_schemes.py"),
                         split_name, "--test-negative-ratio", str(arguments.test_negative_ratio),
                         "--heuristic-top-rate", str(arguments.heuristic_top_rate),
                         "--max-shortfall-rate", str(arguments.max_shortfall_rate)]
    if arguments.exclude_training_negatives:
        command_arguments.append("--exclude-training-negatives")
    if arguments.drop_repeated_negatives:
        command_arguments.append("--drop-repeated-negatives")
    if scheme_layout.is_reference_scheme(arguments.test_negative_ratio, arguments.heuristic_top_rate,
                                         arguments.exclude_training_negatives, arguments.drop_repeated_negatives):
        command_arguments.append("--check-reference")
    if arguments.dry_run:
        run_log.write(f"[dry run] {' '.join(command_arguments)}")
        return "prepared"
    log_path = os.path.join(scheme_layout.build_log_dir(scheme_name), f"test_negatives_{split_name}.log")
    with open(log_path, "a") as scheme_log:
        exit_code = subprocess.call(command_arguments, cwd=scheme_layout.REPOSITORY_ROOT,
                                    env={**os.environ, "PYTHONUNBUFFERED": "1"}, stdout=scheme_log,
                                    stderr=subprocess.STDOUT)
    if exit_code == scheme_layout.SKIPPED_SPLIT_EXIT_CODE:
        run_log.write(describe_skipped_split(scheme_name, split_name))
        return "skipped"
    run_log.write(f"{split_name}: test negatives and fold inputs {'built' if exit_code == 0 else 'FAILED'} "
                  f"({log_path})")
    return "prepared" if exit_code == 0 else "failed"


def run_ablation(arguments):
    scheme_name = scheme_layout.build_scheme_name(arguments.test_negative_ratio, arguments.heuristic_top_rate,
                                                  arguments.exclude_training_negatives,
                                                  arguments.drop_repeated_negatives)
    python_by_environment, environment_by_key = load_interpreters(arguments.python_paths)
    method_names = (list(method_registry.DEFAULT_METHOD_ORDER) if arguments.methods == ["all"] else arguments.methods)
    unknown_methods = set(method_names) - set(method_registry.METHODS)
    assert not unknown_methods, f"unknown methods {unknown_methods}; known: {', '.join(method_registry.METHODS)}"
    split_names = list(scheme_layout.LEAF_SPLIT_NAMES) if arguments.splits == ["all"] else arguments.splits
    seed_indices = [int(seed) for seed in arguments.seeds.split(",")]
    fold_numbers = [int(fold) for fold in arguments.folds.split(",") if fold]
    old_repo_dir = choose_old_repo_dir(arguments.old_repo_dir)
    log_dir = scheme_layout.build_log_dir(scheme_name)
    os.makedirs(log_dir, exist_ok=True)
    run_log = RunLog(os.path.join(log_dir, f"run_{datetime.datetime.now():%Y%m%d_%H%M%S}.log"))
    run_log.write(f"scheme {scheme_name} ({scheme_layout.build_scheme_dir(scheme_name)}); methods {method_names}; "
                  f"splits {split_names}; seeds {seed_indices}; folds {fold_numbers or 'all'}; device "
                  f"{arguments.device}; {arguments.n_jobs} jobs, {arguments.n_gpu_jobs} GPU jobs; old repo "
                  f"{old_repo_dir}")
    unexpanded_interpreters = sorted(key for key, interpreter in python_by_environment.items() if "$" in interpreter)
    if unexpanded_interpreters and not arguments.dry_run:
        run_log.write(f"STOPPED: the interpreters of {unexpanded_interpreters} name an unset variable "
                      f"({python_by_environment[unexpanded_interpreters[0]]}); for python_paths/server.json run "
                      f"export CONDA_ENVS_DIR=\"$(conda info --base)/envs\" first")
        return 2
    missing_interpreters = sorted({key for key in python_by_environment if key in method_registry.ENVIRONMENT_KEYS
                                   and not os.path.exists(python_by_environment[key])})
    if missing_interpreters and not arguments.dry_run:
        run_log.write(f"warning: missing interpreters for {missing_interpreters}; their methods will fail")
    preparation_by_split = {split_name: prepare_scheme_split(split_name, arguments, python_by_environment,
                                                             scheme_name, run_log) for split_name in split_names}
    prepared_splits = [split_name for split_name, status in preparation_by_split.items() if status == "prepared"]
    skipped_splits = [split_name for split_name, status in preparation_by_split.items() if status == "skipped"]
    unbuilt_splits = [split_name for split_name, status in preparation_by_split.items() if status == "failed"]
    if skipped_splits or unbuilt_splits:
        run_log.write(f"running on {prepared_splits}; skipped (cannot give 1:{arguments.test_negative_ratio}): "
                      f"{skipped_splits or 'none'}; test negatives FAILED: {unbuilt_splits or 'none'}")
    gpu_slots = threading.Semaphore(max(1, arguments.n_gpu_jobs))
    failures = []

    def run_job(method_name, split_name):
        try:
            run_method_on_split(method_name, split_name)
        finally:
            job_done_events[(method_name, split_name)].set()

    def run_method_on_split(method_name, split_name):
        method = method_registry.METHODS[method_name]
        job_device = "cpu" if method_name in arguments.cpu_methods else arguments.device
        uses_gpu = job_device.startswith("cuda") and method.is_cuda_capable
        base_environment = {**os.environ, **scheme_layout.build_scheme_environment(scheme_name, split_name),
                            "ACIIDS_OLD_REPO_DIR": old_repo_dir, "PYTHONUNBUFFERED": "1"}
        if (method.runs_after, split_name) in job_done_events:
            run_log.write(f"{method_name} {split_name} waits for {method.runs_after} {split_name}")
            job_done_events[(method.runs_after, split_name)].wait()
        start_time = time.time()
        if uses_gpu:
            gpu_slots.acquire()
        try:
            run_log.write(f"start {method_name} {split_name}" + (" (GPU slot)" if uses_gpu else ""))
            for seed_index in seed_indices:
                log_path = os.path.join(log_dir, f"{method_name}_{split_name}_seed{seed_index}.log")
                for command in method_registry.build_method_commands(
                        method_name, split_name, seed_index, job_device, fold_numbers, python_by_environment,
                        old_repo_dir):
                    exit_code = run_command(command, python_by_environment, environment_by_key, base_environment,
                                            scheme_name, log_path, run_log, arguments.dry_run)
                    if exit_code != 0:
                        failures.append((method_name, split_name, seed_index, log_path))
                        run_log.write(f"FAILED {method_name} {split_name} seed{seed_index}: exit {exit_code} "
                                      f"(see {log_path})")
                        return
            run_log.write(f"done {method_name} {split_name} in {time.time() - start_time:.0f} s")
        finally:
            if uses_gpu:
                gpu_slots.release()

    # a job that runs after another method's job is queued after every other job, so that it seldom waits
    jobs = sorted([(method_name, split_name) for method_name in method_names for split_name in prepared_splits],
                  key=lambda job: bool(method_registry.METHODS[job[0]].runs_after))
    job_done_events = {job: threading.Event() for job in jobs}
    with ThreadPoolExecutor(max_workers=max(1, arguments.n_jobs)) as executor:
        for future in [executor.submit(run_job, method_name, split_name) for method_name, split_name in jobs]:
            future.result()
    if not arguments.dry_run:
        subprocess.call([python_by_environment["project"], os.path.join(ABLATION_DIR, "summarize_ablation.py"),
                         scheme_name], cwd=scheme_layout.REPOSITORY_ROOT)
    run_log.write(f"finished: {len(jobs) - len(failures)} of {len(jobs)} jobs done" +
                  ("; failed: " + ", ".join(f"{method} {split} seed{seed}" for method, split, seed, _ in failures)
                   if failures else "") +
                  (f"; skipped splits (cannot give 1:{arguments.test_negative_ratio}): {', '.join(skipped_splits)}"
                   if skipped_splits else "") +
                  (f"; splits whose test negatives FAILED: {', '.join(unbuilt_splits)}" if unbuilt_splits else ""))
    return 1 if failures or unbuilt_splits else 0


if __name__ == "__main__":
    sys.exit(run_ablation(parse_arguments()))
