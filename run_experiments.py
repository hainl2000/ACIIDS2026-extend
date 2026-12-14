"""Run the experiment variants on every split and fold in parallel, log everything, then package the results.

    python run_experiments.py [--variants all | <tag or pattern> ...] [--splits all | <split> ...] [--folds 1 ...]
                              [--n-jobs N]
                              [--seed-index K] [--device cpu|cuda] [--dataset-dir DIR] [--disease-ontology-obo PATH]
                              [--skip-validation] [--with-periodic-sensitivity] [--package-node-embeddings] [--dry-run]

--variants takes tags of config.VARIANTS_BY_TAG or shell patterns ("five_features_with_graphmae_*"); default all.
--device cuda trains the node-embedding models (masked VGAE, structured-mask VGAE, GraphMAE) on the GPU, with
deterministic CUDA algorithms; the pair classifier stays on the CPU (one thread per job). The parallel jobs share the
GPU.

One job per (split, fold, node-embedding model and size): the variants that read the same node embeddings of a fold
run one after the other in one job, so every embedding model is trained once per graph (cache/node_embeddings/). For
each of its variants a job runs run_cross_validation.py (test pairs) and, for the linear-encoding variants, the
validation AUC (run_cross_validation.py validation). The jobs of the slowest embedding models start first. Every
finished result is cached, so a run that was stopped resumes where it stopped when it is started again.

Logs, in logs/experiments/<run id>/: run.log (machine, versions, settings, every job's start, end, duration and exit
code, failures) and jobs/<split>_fold<k>_<embeddings>.log (the output of the job's commands). At the end: the
summaries (logs/cross_fitted_ldagm/summary_<split>.csv, validation_summary.csv) and results_<run id>.tar.gz with the
fold results, the validation results, the summaries and the logs: the file to send back.
"""
import argparse
import fnmatch
import glob
import logging
import os
import platform
import subprocess
import sys
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
SPLIT_NAMES = ("dataset2_v2026", "dataset1_v2026_leaf", "dataset2_v2026_leaf")
N_FOLDS = 5
# start order of the jobs: the slowest node-embedding models first, then the larger embeddings
EMBEDDING_MODEL_START_RANK = {"graphmae": 0, "structured_masked_vgae": 1, "masked_vgae": 2, "no_embeddings": 3}
PERIODIC_SENSITIVITY_BASE_VARIANT = "five_features_with_embeddings_concatenated_hidden_dim_100"


@dataclass
class Job:
    split_name: str
    fold_number: int
    embedding_key: str                      # e.g. "graphmae_dim256", "no_embeddings"
    start_rank: tuple
    commands: list = field(default_factory=list)   # each: list of arguments after the Python executable

    @property
    def name(self):
        return f"{self.split_name}_fold{self.fold_number}_{self.embedding_key}"


def _parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variants", nargs="+", default=["all"])
    parser.add_argument("--splits", nargs="+", default=["all"])
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(1, N_FOLDS + 1)),
                        help="fold numbers (1-5); a quick test: --folds 1")
    parser.add_argument("--n-jobs", type=int, default=os.cpu_count(), help="parallel jobs, one thread each")
    parser.add_argument("--seed-index", type=int, default=0)
    parser.add_argument("--device", default="cpu", help="device of the node-embedding models: cpu, cuda or cuda:<k>")
    parser.add_argument("--dataset-dir", help="folder holding the split folders (default: config.DATASET_DIR)")
    parser.add_argument("--disease-ontology-obo", help="path of doid.obo (default: config.DISEASE_ONTOLOGY_OBO_PATH)")
    parser.add_argument("--skip-validation", action="store_true", help="no validation AUC for the linear variants")
    parser.add_argument("--with-periodic-sensitivity", action="store_true",
                        help=f"also run run_periodic_sensitivity.py on {PERIODIC_SENSITIVITY_BASE_VARIANT}")
    parser.add_argument("--package-node-embeddings", action="store_true",
                        help="also put cache/node_embeddings/ (large) into the results archive")
    parser.add_argument("--dry-run", action="store_true", help="list the jobs and stop")
    return parser.parse_args()


def _set_data_paths(arguments):
    """Before config is imported: the data paths of the subprocesses and of this process."""
    if arguments.dataset_dir:
        os.environ["ACIIDS_DATASET_DIR"] = os.path.abspath(arguments.dataset_dir)
    if arguments.disease_ontology_obo:
        os.environ["ACIIDS_DISEASE_ONTOLOGY_OBO_PATH"] = os.path.abspath(arguments.disease_ontology_obo)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["ACIIDS_EMBEDDING_DEVICE"] = arguments.device


def choose_variant_tags(requested_variants, variant_tags):
    """The tags of variant_tags that match a requested tag or pattern, in config order."""
    if requested_variants == ["all"]:
        return list(variant_tags)
    chosen_tags = [tag for tag in variant_tags if any(fnmatch.fnmatchcase(tag, pattern)
                                                      for pattern in requested_variants)]
    unmatched_patterns = [pattern for pattern in requested_variants
                          if not any(fnmatch.fnmatchcase(tag, pattern) for tag in variant_tags)]
    if unmatched_patterns:
        sys.exit(f"no variant matches {unmatched_patterns}; tags: {list(variant_tags)}")
    return chosen_tags


def build_jobs(config, variant_tags, split_names, fold_numbers, seed_index, use_validation, use_periodic_sensitivity):
    """[Job] in start order."""
    jobs_by_key = {}
    for split_name in split_names:
        for fold_number in fold_numbers:
            for variant_tag in variant_tags:
                variant = config.VARIANTS_BY_TAG[variant_tag]
                embedding_model = variant.node_embedding_model if variant.use_node_embeddings else "no_embeddings"
                embedding_key = (embedding_model if embedding_model == "no_embeddings"
                                 else f"{embedding_model}_dim{variant.node_embedding_dim}")
                start_rank = (EMBEDDING_MODEL_START_RANK[embedding_model], -variant.node_embedding_dim)
                job = jobs_by_key.setdefault((split_name, fold_number, embedding_key),
                                             Job(split_name, fold_number, embedding_key, start_rank))
                fold_arguments = [split_name, str(seed_index), str(fold_number)]
                job.commands.append(["run_cross_validation.py", variant_tag] + fold_arguments)
                if use_validation and variant.feature_encoding == "linear":
                    job.commands.append(["run_cross_validation.py", "validation", variant_tag] + fold_arguments)
            if use_periodic_sensitivity:
                base_variant = config.VARIANTS_BY_TAG[PERIODIC_SENSITIVITY_BASE_VARIANT]
                embedding_key = f"{base_variant.node_embedding_model}_dim{base_variant.node_embedding_dim}"
                start_rank = (EMBEDDING_MODEL_START_RANK[base_variant.node_embedding_model],
                              -base_variant.node_embedding_dim)
                job = jobs_by_key.setdefault((split_name, fold_number, embedding_key),
                                             Job(split_name, fold_number, embedding_key, start_rank))
                job.commands.append(["run_periodic_sensitivity.py", PERIODIC_SENSITIVITY_BASE_VARIANT, split_name,
                                     str(seed_index), str(fold_number)])
    return sorted(jobs_by_key.values(), key=lambda job: job.start_rank)


def run_job(job, job_log_dir, run_logger):
    """Run the job's commands one after the other into its log; returns (job, n failed commands, seconds)."""
    start_time = time.time()
    run_logger.info(f"start  {job.name} ({len(job.commands)} commands)")
    n_failed_commands = 0
    with open(f"{job_log_dir}/{job.name}.log", "a") as job_log:
        for command in job.commands:
            command_start_time = time.time()
            job_log.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] $ python {' '.join(command)}\n")
            job_log.flush()
            completed_process = subprocess.run([sys.executable] + command, cwd=REPO_DIR, stdout=job_log,
                                               stderr=subprocess.STDOUT, env=os.environ.copy())
            job_log.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] exit code {completed_process.returncode}, "
                          f"{time.time() - command_start_time:.0f}s\n")
            job_log.flush()
            if completed_process.returncode != 0:
                n_failed_commands += 1
                run_logger.error(f"failed {job.name}: python {' '.join(command)} "
                                 f"(exit code {completed_process.returncode}, see jobs/{job.name}.log)")
    return job, n_failed_commands, time.time() - start_time


def _build_run_logger(run_log_path):
    run_logger = logging.getLogger("run_experiments")
    run_logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    for handler in (logging.FileHandler(run_log_path), logging.StreamHandler(sys.stdout)):
        handler.setFormatter(formatter)
        run_logger.addHandler(handler)
    return run_logger


def _log_machine(run_logger, arguments, config):
    import numpy, pandas, sklearn, torch
    run_logger.info(f"machine: {platform.platform()}, {platform.processor() or platform.machine()}, "
                    f"{os.cpu_count()} CPUs; Python {platform.python_version()}")
    run_logger.info(f"versions: numpy {numpy.__version__}, pandas {pandas.__version__}, scikit-learn "
                    f"{sklearn.__version__}, torch {torch.__version__}")
    if torch.device(config.EMBEDDING_DEVICE).type == "cuda":
        gpu_name = torch.cuda.get_device_name(config.EMBEDDING_DEVICE)
        run_logger.info(f"embedding device: {config.EMBEDDING_DEVICE}, {gpu_name}, CUDA {torch.version.cuda}, "
                        f"CUBLAS_WORKSPACE_CONFIG={os.environ.get('CUBLAS_WORKSPACE_CONFIG')}")
    else:
        run_logger.info(f"embedding device: {config.EMBEDDING_DEVICE}")
    run_logger.info(f"arguments: {vars(arguments)}")
    run_logger.info(f"data: DATASET_DIR={os.path.abspath(config.DATASET_DIR)}, "
                    f"DISEASE_ONTOLOGY_OBO_PATH={os.path.abspath(config.DISEASE_ONTOLOGY_OBO_PATH)}")


def write_summaries(run_logger, split_names, seed_index, use_periodic_sensitivity):
    """Test summaries per split and the validation summary: fold-mean AUC of every variant of config whose folds are all
    done (also those of earlier runs)."""
    import numpy as np
    import pandas as pd
    import config
    import run_cross_validation
    variant_tags = list(config.VARIANTS_BY_TAG)
    summary_dir = "logs/cross_fitted_ldagm"
    os.makedirs(summary_dir, exist_ok=True)
    for split_name in split_names:
        split_summary = run_cross_validation.build_split_summary(variant_tags, split_name, seed_index)
        if not split_summary.empty:
            split_summary.to_csv(f"{summary_dir}/summary_{split_name}.csv", index=False)
            run_logger.info(f"test AUC, {split_name}:\n" + split_summary.pivot(
                index="variant", columns="paper_label", values="auc_mean").round(4).to_string())
    validation_rows = []
    for split_name in split_names:
        for variant_tag in variant_tags:
            result_paths = [run_cross_validation.build_validation_result_path(
                variant_tag, split_name, seed_index, fold_index) for fold_index in range(N_FOLDS)]
            if all(map(os.path.exists, result_paths)):
                validation_rows.append({"variant": variant_tag, "split": split_name, "seed_index": seed_index,
                                        "validation_auc_mean": np.mean([float(np.load(path)["holdout_validation_auc"])
                                                                        for path in result_paths])})
    if validation_rows:
        pd.DataFrame(validation_rows).to_csv(f"{summary_dir}/validation_summary.csv", index=False)
    if use_periodic_sensitivity:
        import run_periodic_sensitivity
        sensitivity_summary = run_periodic_sensitivity.build_sensitivity_summary(PERIODIC_SENSITIVITY_BASE_VARIANT,
                                                                                 seed_index)
        sensitivity_summary.to_csv(f"{summary_dir}/periodic_sensitivity_{PERIODIC_SENSITIVITY_BASE_VARIANT}.csv",
                                   index=False)


def package_results(run_id, run_dir, use_node_embeddings):
    """results_<run id>.tar.gz: fold and validation results, periodic sensitivity results, summaries and this run's
    logs (and the node-embedding caches when use_node_embeddings)."""
    archive_path = f"results_{run_id}.tar.gz"
    result_paths = [path for path in glob.glob("cache/cross_fitted_ldagm_*.npz") + glob.glob(
        "cache/periodic_sensitivity/*.npz") if ".partial." not in path]
    result_paths += glob.glob("logs/cross_fitted_ldagm/*.csv") + [run_dir]
    if use_node_embeddings:
        result_paths += [path for path in glob.glob("cache/node_embeddings/*.npy") if ".partial." not in path]
    with tarfile.open(archive_path, "w:gz") as archive:
        for path in result_paths:
            archive.add(path)
    return archive_path, len(result_paths)


def main():
    arguments = _parse_arguments()
    _set_data_paths(arguments)
    os.chdir(REPO_DIR)
    sys.path.insert(0, REPO_DIR)
    import config
    variant_tags = choose_variant_tags(arguments.variants, config.VARIANTS_BY_TAG)
    split_names = list(SPLIT_NAMES) if arguments.splits == ["all"] else arguments.splits
    assert all(split_name in config.SPLITS for split_name in split_names), f"splits: {list(config.SPLITS)}"
    assert all(1 <= fold_number <= N_FOLDS for fold_number in arguments.folds), f"folds: 1-{N_FOLDS}"
    jobs = build_jobs(config, variant_tags, split_names, arguments.folds, arguments.seed_index,
                      not arguments.skip_validation, arguments.with_periodic_sensitivity)
    if arguments.dry_run:
        for job in jobs:
            print(job.name, *[" ".join(command) for command in job.commands], sep="\n    ")
        print(f"{len(jobs)} jobs, {sum(len(job.commands) for job in jobs)} commands, {len(variant_tags)} variants")
        return

    run_id = time.strftime("%Y%m%d_%H%M%S")
    run_dir = f"logs/experiments/{run_id}"
    job_log_dir = f"{run_dir}/jobs"
    os.makedirs(job_log_dir, exist_ok=True)
    run_logger = _build_run_logger(f"{run_dir}/run.log")
    import torch
    if torch.device(arguments.device).type == "cuda" and not torch.cuda.is_available():
        run_logger.error(f"--device {arguments.device}: CUDA is not available to this torch build "
                         f"({torch.__version__})")
        sys.exit(1)
    _log_machine(run_logger, arguments, config)
    missing_split_dirs = [split_name for split_name in split_names
                          if not os.path.isdir(f"{config.DATASET_DIR}/{split_name}")]
    if missing_split_dirs or not os.path.exists(config.DISEASE_ONTOLOGY_OBO_PATH):
        run_logger.error(f"data not found: split folders {missing_split_dirs} under {config.DATASET_DIR}, "
                         f"or {config.DISEASE_ONTOLOGY_OBO_PATH}; see README.md")
        sys.exit(1)
    run_logger.info(f"{len(jobs)} jobs, {sum(len(job.commands) for job in jobs)} commands, {len(variant_tags)} "
                    f"variants x {len(split_names)} splits x {len(arguments.folds)} folds, "
                    f"{arguments.n_jobs} in parallel")
    run_logger.info("variants: " + ", ".join(variant_tags))

    start_time = time.time()
    failed_job_names = []
    n_finished_jobs = 0
    progress_lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=arguments.n_jobs) as executor:
        job_futures = [executor.submit(run_job, job, job_log_dir, run_logger) for job in jobs]
        for job_future in as_completed(job_futures):
            job, n_failed_commands, job_seconds = job_future.result()
            with progress_lock:
                n_finished_jobs += 1
                if n_failed_commands:
                    failed_job_names.append(job.name)
                elapsed_hours = (time.time() - start_time) / 3600
                run_logger.info(f"finish {job.name}: {job_seconds / 60:.1f} min, {n_failed_commands} failed commands"
                                f" | {n_finished_jobs}/{len(jobs)} jobs done, {elapsed_hours:.2f} h elapsed")

    write_summaries(run_logger, split_names, arguments.seed_index, arguments.with_periodic_sensitivity)
    archive_path, n_archived_paths = package_results(run_id, run_dir, arguments.package_node_embeddings)
    run_logger.info(f"done in {(time.time() - start_time) / 3600:.2f} h; {len(failed_job_names)} failed jobs"
                    + (f": {failed_job_names}" if failed_job_names else ""))
    run_logger.info(f"results archive: {os.path.abspath(archive_path)} ({n_archived_paths} paths)")
    sys.exit(1 if failed_job_names else 0)


if __name__ == "__main__":
    main()
