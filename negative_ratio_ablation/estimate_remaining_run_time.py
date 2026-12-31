"""Estimate when a run of run_updated_dataset_experiments.py, or of one run_ablation.py call, ends, from its log
(standard library only; it reads the log and the saved score files and changes nothing).

    python3 negative_ratio_ablation/estimate_remaining_run_time.py updated_datasets.out [--now "2026-12-29 14:00:00"]

The current stage: its jobs (the methods and splits of its run_ablation.py call, in run_ablation.build_jobs order) are
replayed on its workers and GPU slots (--n-jobs and --n-gpu-jobs, read from the log). A running job keeps its worker
until its expected end; a job not started yet takes the next free worker, and a free GPU slot if it is a GPU job, after
the job it waits for (runs_after). A job's expected duration is the mean of the finished jobs of the same method on the
same split (this stage first, then any stage of the log; from its "start" line to its "done" line: the "in N s" of the
"done" line also counts the wait for a GPU slot; a split setup command, run in the first stage only, left out), else
a method term times a split term (DurationEstimator); a
job whose score files are already saved takes SAVED_JOB_SECONDS. The later stages of
run_updated_dataset_experiments.build_stages follow one after another, without the splits a stage is expected to skip.

A rough estimate: a real worker also waits while holding a job (for a GPU slot, for the job it runs after), and a
method not seen yet on a split gets a guessed duration. It gets better as more jobs finish.
"""
import argparse
import ast
import collections
import datetime
import heapq
import math
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import method_registry
import run_ablation
import run_updated_dataset_experiments
import scheme_layout

TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
SAVED_JOB_SECONDS = 15                # a job whose score files exist only starts and exits
SHORTEST_TRAINED_JOB_SECONDS = 30     # a shorter job may have found its scores saved: used only within its stage
DEFAULT_SECONDS_PER_COST_UNIT = 300   # before any job has finished
RUNNING_OVERRUN_RATE = 0.25           # a job past its expected duration is given this fraction of its time so far
MODEL_FIT_ITERATIONS = 30
SPLIT_SIZE_EXPONENT = 0.6             # a split never seen: its seconds grow as (lncRNA-disease pairs) ** this
# Splits a stage of a higher ratio is expected to skip when its test-negative report is not written yet: worst fold's
# D/H shortfall above the 3% allowed (README, "Updated datasets (v2026)": LncRNADisease v2026 3.4% and MNDR v2026 9.7%
# at 1:2, Fu 4.3% at 1:3).
EXPECTED_SKIPPED_SPLITS_BY_RATIO = {
    2: ("lncrnadisease_benchmark_v2026_leaf", "mndr_benchmark_v2026_leaf"),
    3: ("lncrnadisease_benchmark_v2026_leaf", "mndr_benchmark_v2026_leaf", "dataset1_v2026_leaf"),
    4: ("lncrnadisease_benchmark_v2026_leaf", "mndr_benchmark_v2026_leaf", "dataset1_v2026_leaf"),
    5: ("lncrnadisease_benchmark_v2026_leaf", "mndr_benchmark_v2026_leaf", "dataset1_v2026_leaf"),
}
TIMESTAMP_PATTERN = r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) "
JOB_LABEL_PATTERN = r"(\S+) (\S+)(?: fold(\d+))?"
START_LINE_PATTERN = re.compile(TIMESTAMP_PATTERN + "start " + JOB_LABEL_PATTERN + r"(?: \(GPU slot\))?$")
DONE_LINE_PATTERN = re.compile(TIMESTAMP_PATTERN + "done " + JOB_LABEL_PATTERN + r" in (\d+) s$")
FAILED_LINE_PATTERN = re.compile(TIMESTAMP_PATTERN + "FAILED " + JOB_LABEL_PATTERN + r" seed\d+: exit")
SCHEME_LINE_PATTERN = re.compile(TIMESTAMP_PATTERN + r"scheme (\S+) .*; methods (\[.*?\]); splits (\[.*?\]); "
                                 r"seeds (\[.*?\]); folds [^;]*; device (\S+); (\d+) jobs, (\d+) GPU jobs;")
RUNNING_ON_LINE_PATTERN = re.compile(TIMESTAMP_PATTERN + r"running on (\[.*?\]);")
STAGE_HEADER_PATTERN = re.compile(r"^=== (\S+): (\S+), splits (\[.*?\]), ")
COMMAND_LINE_PATTERN = re.compile(r"^=== \d{4}-\d\d-\d\d \d\d:\d\d:\d\d (.*)$")   # a job log's command line
COMMAND_EXIT_PATTERN = re.compile(r"^=== exit -?\d+ after (\d+) s$")


class StageLog:
    """What the log says about one run_ablation.py call: its settings, and the start / end of each of its jobs (a job
    is (method, split, fold number or None)); times are datetime."""

    def __init__(self, stage_name):
        self.stage_name = stage_name
        self.scheme_name = None
        self.method_names = []
        self.split_names = []
        self.prepared_split_names = None
        self.seed_indices = [0]
        self.device = "cpu"
        self.n_workers = 1
        self.n_gpu_slots = 1
        self.start_time_by_job = {}
        self.end_time_by_job = {}
        self.seconds_by_job = {}
        self.failed_jobs = set()


def _parse_job(method_name, split_name, fold_text):
    return method_name, split_name, int(fold_text) if fold_text else None


def load_stage_logs(log_path, now):
    """[StageLog] of the log, in order: one per '=== <stage>' header of run_updated_dataset_experiments.py, or one for
    a log of a single run_ablation.py call. Lines after `now` are left out (to replay a past moment)."""
    stage_logs = []
    with open(log_path, errors="replace") as log_file:
        for line in log_file:
            line = line.rstrip("\n")
            timestamp_match = re.match(TIMESTAMP_PATTERN, line)
            if timestamp_match and datetime.datetime.strptime(timestamp_match.group(1), TIME_FORMAT) > now:
                break
            header_match = STAGE_HEADER_PATTERN.match(line)
            if header_match:
                stage_logs.append(StageLog(header_match.group(1)))
                continue
            scheme_match = SCHEME_LINE_PATTERN.match(line)
            if scheme_match:
                if not stage_logs or stage_logs[-1].scheme_name is not None:
                    stage_logs.append(StageLog("run_ablation"))
                stage_log = stage_logs[-1]
                stage_log.scheme_name = scheme_match.group(2)
                stage_log.method_names = ast.literal_eval(scheme_match.group(3))
                stage_log.split_names = ast.literal_eval(scheme_match.group(4))
                stage_log.seed_indices = ast.literal_eval(scheme_match.group(5))
                stage_log.device = scheme_match.group(6)
                stage_log.n_workers, stage_log.n_gpu_slots = int(scheme_match.group(7)), int(scheme_match.group(8))
                continue
            if not stage_logs:
                continue
            stage_log = stage_logs[-1]
            running_on_match = RUNNING_ON_LINE_PATTERN.match(line)
            start_match = START_LINE_PATTERN.match(line)
            done_match = DONE_LINE_PATTERN.match(line)
            failed_match = FAILED_LINE_PATTERN.match(line)
            if running_on_match:
                stage_log.prepared_split_names = ast.literal_eval(running_on_match.group(2))
            elif start_match:
                job = _parse_job(*start_match.group(2, 3, 4))
                stage_log.start_time_by_job[job] = datetime.datetime.strptime(start_match.group(1), TIME_FORMAT)
            elif done_match:
                job = _parse_job(*done_match.group(2, 3, 4))
                stage_log.end_time_by_job[job] = datetime.datetime.strptime(done_match.group(1), TIME_FORMAT)
                # "in N s" counts from before the job waited for a GPU slot; its "start" line is written after
                stage_log.seconds_by_job[job] = ((stage_log.end_time_by_job[job] -
                                                  stage_log.start_time_by_job[job]).total_seconds()
                                                 if job in stage_log.start_time_by_job else int(done_match.group(5)))
            elif failed_match:
                job = _parse_job(*failed_match.group(2, 3, 4))
                stage_log.end_time_by_job[job] = datetime.datetime.strptime(failed_match.group(1), TIME_FORMAT)
                stage_log.failed_jobs.add(job)
    return stage_logs


def compute_job_fold_count(job):
    """Number of folds the job runs: one, or all of them for a method that runs a split's folds in one job."""
    return 1 if job[2] else method_registry.N_FOLDS


def compute_job_cost(job):
    """relative_cost of the job's method, times the number of folds the job runs."""
    return method_registry.METHODS[job[0]].relative_cost * compute_job_fold_count(job)


class DurationEstimator:
    """Expected seconds of a job, from the finished jobs of the log. A job of a (method, split) seen finished: their
    mean (this stage's first). Else log seconds per fold = method term + split term, fitted on the means of the (method,
    split) seen; a method never seen gets the mean term per unit of relative_cost, and a split never seen the mean term
    per SPLIT_SIZE_EXPONENT of its number of lncRNA-disease pairs (jobs are ordered longest first, so the small splits
    are seen last)."""

    def __init__(self, stage_logs):
        self.seconds_by_stage_method_split = {}
        self.seconds_by_method_split = {}
        for stage_index, stage_log in enumerate(stage_logs):
            for job, seconds in stage_log.seconds_by_job.items():
                if job[0] not in method_registry.METHODS:
                    continue
                run_seconds = load_job_seconds_without_split_setup(stage_log, job)
                seconds = seconds if run_seconds is None else run_seconds
                seconds_per_fold = seconds / compute_job_fold_count(job)
                self.seconds_by_stage_method_split.setdefault((stage_index, job[0], job[1]), []).append(seconds_per_fold)
                if seconds >= SHORTEST_TRAINED_JOB_SECONDS:     # a shorter job in another stage may have found its scores
                    self.seconds_by_method_split.setdefault((job[0], job[1]), []).append(seconds_per_fold)
        log_seconds_by_method_split = {method_split: math.log(statistics.mean(observed_seconds))
                                       for method_split, observed_seconds in self.seconds_by_method_split.items()}
        self.method_terms = {method_name: 0.0 for method_name, _ in log_seconds_by_method_split}
        self.split_terms = {split_name: 0.0 for _, split_name in log_seconds_by_method_split}
        for _ in range(MODEL_FIT_ITERATIONS):
            for method_name in self.method_terms:
                self.method_terms[method_name] = statistics.mean(
                    log_seconds - self.split_terms[split_name]
                    for (other_method_name, split_name), log_seconds in log_seconds_by_method_split.items()
                    if other_method_name == method_name)
            for split_name in self.split_terms:
                self.split_terms[split_name] = statistics.mean(
                    log_seconds - self.method_terms[method_name]
                    for (method_name, other_split_name), log_seconds in log_seconds_by_method_split.items()
                    if other_split_name == split_name)
        self.method_term_per_log_cost = (statistics.mean(
            method_term - math.log(method_registry.METHODS[method_name].relative_cost)
            for method_name, method_term in self.method_terms.items()) if self.method_terms else None)
        observed_split_sizes = {split_name: load_split_pair_count(split_name) for split_name in self.split_terms}
        sized_split_names = [split_name for split_name, n_pairs in observed_split_sizes.items() if n_pairs]
        self.split_term_per_log_size = (statistics.mean(
            self.split_terms[split_name] - SPLIT_SIZE_EXPONENT * math.log(observed_split_sizes[split_name])
            for split_name in sized_split_names) if sized_split_names else None)

    def compute_job_seconds(self, stage_index, job):
        method_name, split_name, _ = job
        for observed_seconds in (self.seconds_by_stage_method_split.get((stage_index, method_name, split_name)),
                             self.seconds_by_method_split.get((method_name, split_name))):
            if observed_seconds:
                return statistics.mean(observed_seconds) * compute_job_fold_count(job)
        if not self.method_terms:
            return DEFAULT_SECONDS_PER_COST_UNIT * compute_job_cost(job)
        method_term = self.method_terms.get(method_name)
        if method_term is None:
            method_term = self.method_term_per_log_cost + math.log(method_registry.METHODS[method_name].relative_cost)
        split_term = self.split_terms.get(split_name)
        if split_term is None:
            n_pairs = load_split_pair_count(split_name)
            split_term = (self.split_term_per_log_size + SPLIT_SIZE_EXPONENT * math.log(n_pairs)
                          if n_pairs and self.split_term_per_log_size is not None
                          else statistics.mean(self.split_terms.values()))
        return math.exp(method_term + split_term) * compute_job_fold_count(job)


def build_split_setup_command_texts(stage_log, job):
    """The argument texts of the job's split setup commands (method_registry MethodCommand.is_split_setup: run once per
    split for every scheme, then skipped), e.g. LDAGM's input build; empty for most methods."""
    method_name, split_name, fold_number = job
    split_setup_command_texts = set()
    for seed_index in stage_log.seed_indices:
        for command in method_registry.build_method_commands(
                method_name, split_name, seed_index, stage_log.device, [fold_number] if fold_number else [],
                collections.defaultdict(str), ""):
            if command.is_split_setup:
                split_setup_command_texts.add(" ".join(command.arguments).replace("{scheme}", stage_log.scheme_name))
    return split_setup_command_texts


def load_job_seconds_without_split_setup(stage_log, job):
    """Seconds of a finished job's commands other than its split setup, from its job logs (<scheme>/logs/<method>_<split>
    _seed<k>[_fold<k>].log: run_ablation.execute_command writes each command's line and its "=== exit <code> after <N>
    s"; of a command run twice, the last). None for a job without a split setup command or without its logs: its
    duration from the run log then stands. A split setup runs in the first stage only (LDAGM's input build of
    HGCMLDA-D2 v2026 took over an hour of its fold jobs), so it is no part of a job's duration in the later stages."""
    split_setup_command_texts = build_split_setup_command_texts(stage_log, job)
    if not split_setup_command_texts:
        return None
    method_name, split_name, fold_number = job
    run_seconds = 0
    for seed_index in stage_log.seed_indices:
        job_log_path = os.path.join(scheme_layout.build_log_dir(stage_log.scheme_name),
                                    f"{method_name}_{split_name}_seed{seed_index}" +
                                    (f"_fold{fold_number}" if fold_number else "") + ".log")
        if not os.path.exists(job_log_path):
            return None
        seconds_by_command_text = {}
        command_text = None
        with open(job_log_path, errors="replace") as job_log_file:
            for line in job_log_file:
                command_match = COMMAND_LINE_PATTERN.match(line)
                exit_match = COMMAND_EXIT_PATTERN.match(line)
                if command_match:
                    command_text = command_match.group(1)
                elif exit_match and command_text is not None:
                    seconds_by_command_text[command_text] = int(exit_match.group(1))
                    command_text = None
        run_seconds += sum(seconds for text, seconds in seconds_by_command_text.items()
                           if not any(text.endswith(setup_text) for setup_text in split_setup_command_texts))
    return run_seconds


def load_split_pair_count(split_name):
    """Number of lncRNA-disease pairs of the split (rows of index/positive_ij.npy plus index/negative_ij.npy, read from
    their .npy headers), or None when its folder is not found."""
    try:
        index_dir = os.path.join(scheme_layout.find_dataset_dir(split_name), split_name, "index")
    except FileNotFoundError:
        return None
    n_pairs = 0
    for file_name in ("positive_ij.npy", "negative_ij.npy"):
        try:
            with open(os.path.join(index_dir, file_name), "rb") as index_file:
                shape_match = re.search(rb"'shape': \((\d+),", index_file.read(256))
        except OSError:
            return None
        if not shape_match:
            return None
        n_pairs += int(shape_match.group(1))
    return n_pairs


def is_job_saved(scheme_name, job, seed_indices):
    """True when every score file the job writes exists (<scheme>/results/<score method>/...json)."""
    method_name, split_name, fold_number = job
    score_method_name = method_registry.METHODS[method_name].score_method_name
    fold_numbers = [fold_number] if fold_number else range(1, method_registry.N_FOLDS + 1)
    return all(os.path.exists(os.path.join(scheme_layout.build_result_dir(scheme_name), score_method_name,
                                           f"{score_method_name}_{split_name}_seed{seed_index}_fold{number}.json"))
               for seed_index in seed_indices for number in fold_numbers)


def find_prerequisite_job(job, jobs):
    """The job this job waits for (runs_after, same split and fold, or the split's job), if it is in jobs."""
    runs_after = method_registry.METHODS[job[0]].runs_after
    for prerequisite_job in ((runs_after, job[1], job[2]), (runs_after, job[1], None)):
        if runs_after and prerequisite_job in jobs:
            return prerequisite_job
    return None


def compute_stage_end_time(jobs, stage_log, stage_index, begin_time, duration_estimator):
    """Expected end (seconds since the epoch) of the stage's jobs, replayed from begin_time (see the module
    docstring). stage_log gives the jobs already finished or running (none for a later stage)."""
    begin_seconds = begin_time.timestamp()
    is_gpu_device = stage_log.device.startswith("cuda")
    end_seconds_by_job = {job: end_time.timestamp() for job, end_time in stage_log.end_time_by_job.items()}
    running_end_seconds, running_gpu_end_seconds = [], []
    for job, start_time in stage_log.start_time_by_job.items():
        if job in end_seconds_by_job:
            continue
        elapsed_seconds = begin_seconds - start_time.timestamp()
        expected_end_seconds = max(start_time.timestamp() + duration_estimator.compute_job_seconds(stage_index, job),
                                   begin_seconds + RUNNING_OVERRUN_RATE * elapsed_seconds)
        end_seconds_by_job[job] = expected_end_seconds
        running_end_seconds.append(expected_end_seconds)
        if is_gpu_device and method_registry.METHODS[job[0]].is_cuda_capable:
            running_gpu_end_seconds.append(expected_end_seconds)
    worker_free_seconds = running_end_seconds + [begin_seconds] * max(0, stage_log.n_workers - len(running_end_seconds))
    gpu_free_seconds = running_gpu_end_seconds + [begin_seconds] * max(0, stage_log.n_gpu_slots -
                                                                       len(running_gpu_end_seconds))
    heapq.heapify(worker_free_seconds)
    heapq.heapify(gpu_free_seconds)
    job_set = set(jobs)
    for job in jobs:
        if job in end_seconds_by_job:
            continue
        job_start_seconds = heapq.heappop(worker_free_seconds)
        prerequisite_job = find_prerequisite_job(job, job_set)
        if prerequisite_job in end_seconds_by_job:
            job_start_seconds = max(job_start_seconds, end_seconds_by_job[prerequisite_job])
        is_gpu_job = is_gpu_device and method_registry.METHODS[job[0]].is_cuda_capable
        if is_gpu_job:
            job_start_seconds = max(job_start_seconds, heapq.heappop(gpu_free_seconds))
        job_seconds = (SAVED_JOB_SECONDS if is_job_saved(stage_log.scheme_name, job, stage_log.seed_indices)
                       else duration_estimator.compute_job_seconds(stage_index, job))
        end_seconds_by_job[job] = job_start_seconds + job_seconds
        heapq.heappush(worker_free_seconds, end_seconds_by_job[job])
        if is_gpu_job:
            heapq.heappush(gpu_free_seconds, end_seconds_by_job[job])
    return max([begin_seconds] + [end_seconds_by_job[job] for job in jobs if job in end_seconds_by_job])


def build_later_stage_logs(stage_logs, current_stage_log):
    """StageLogs (no job started) of the stages of run_updated_dataset_experiments.build_stages after the current one,
    with the current stage's workers. The later stages are those of the default parts when the current stage is one of
    theirs, else those of the random_split, leaf_split_seeds and cold_start parts (run in a call of their own, with
    their default seeds). A stage of the default parts keeps the current stage's seeds. A run started before the MNDR stage existed
    (its first stage lists MNDR) has no mndr_ratio_1 stage."""
    stages = run_updated_dataset_experiments.build_stages([1, 2, 3, 4, 5])
    stage_names = [stage[0] for stage in stages]
    is_default_part_stage = current_stage_log.stage_name in stage_names
    if not is_default_part_stage:
        stages = run_updated_dataset_experiments.build_stages([1], ("random_split", "leaf_split_seeds", "cold_start"))
        stage_names = [stage[0] for stage in stages]
    if current_stage_log.stage_name not in stage_names:
        return []
    is_run_without_mndr_stage = run_updated_dataset_experiments.MNDR_SPLIT_NAME in stage_logs[0].split_names
    later_stage_logs = []
    for stage_name, test_negative_ratio, split_names, method_names, max_shortfall_rate, seed_text in stages[
            stage_names.index(current_stage_log.stage_name) + 1:]:
        if stage_name == "mndr_ratio_1" and is_run_without_mndr_stage:
            continue
        stage_log = StageLog(stage_name)
        stage_log.scheme_name = run_updated_dataset_experiments.build_clean_scheme_name(test_negative_ratio)
        stage_log.method_names, stage_log.split_names = method_names, split_names
        stage_log.seed_indices = (current_stage_log.seed_indices if is_default_part_stage
                                  else [int(seed_index) for seed_index in seed_text.split(",")])
        stage_log.device = current_stage_log.device
        stage_log.n_workers, stage_log.n_gpu_slots = current_stage_log.n_workers, current_stage_log.n_gpu_slots
        stage_log.prepared_split_names = [
            split_name for split_name in split_names
            if not is_split_expected_skipped(stage_log.scheme_name, split_name, test_negative_ratio, max_shortfall_rate)]
        later_stage_logs.append(stage_log)
    return later_stage_logs


def is_split_expected_skipped(scheme_name, split_name, test_negative_ratio, max_shortfall_rate):
    """The split's test-negative report, if it was written with the stage's shortfall limit, else
    EXPECTED_SKIPPED_SPLITS_BY_RATIO."""
    split_report = scheme_layout.load_test_negative_report(scheme_name, split_name)
    if split_report is not None and abs(split_report.get("max_shortfall_rate", -1.0) - max_shortfall_rate) < 1e-12:
        return bool(split_report["is_skipped"])
    return split_name in EXPECTED_SKIPPED_SPLITS_BY_RATIO.get(test_negative_ratio, ())


def format_duration(seconds):
    return f"{seconds / 3600:.1f} h" if seconds >= 3600 else f"{seconds / 60:.0f} min"


def run_estimate(log_path, now):
    stage_logs = [stage_log for stage_log in load_stage_logs(log_path, now) if stage_log.scheme_name]
    if not stage_logs:
        print("no run_ablation.py call in the log yet")
        return
    duration_estimator = DurationEstimator(stage_logs)
    current_stage_log = stage_logs[-1]
    current_stage_index = len(stage_logs) - 1
    stage_end_seconds = now.timestamp()
    for stage_index, stage_log in [(current_stage_index, current_stage_log)] + [
            (current_stage_index + offset, stage_log)
            for offset, stage_log in enumerate(build_later_stage_logs(stage_logs, current_stage_log), start=1)]:
        unknown_methods = [method_name for method_name in stage_log.method_names
                           if method_name not in method_registry.METHODS]
        if unknown_methods:
            print(f"stage {stage_log.stage_name}: methods unknown to method_registry {unknown_methods}; stopped")
            return
        split_names = stage_log.prepared_split_names if stage_log.prepared_split_names is not None else stage_log.split_names
        jobs = run_ablation.build_jobs(stage_log.method_names, split_names, [])
        begin_time = datetime.datetime.fromtimestamp(stage_end_seconds)
        stage_end_seconds = compute_stage_end_time(jobs, stage_log, stage_index, begin_time, duration_estimator)
        n_finished = sum(job in stage_log.end_time_by_job for job in jobs)
        n_running = sum(job in stage_log.start_time_by_job and job not in stage_log.end_time_by_job for job in jobs)
        n_saved = sum(job not in stage_log.start_time_by_job and is_job_saved(stage_log.scheme_name, job,
                                                                              stage_log.seed_indices) for job in jobs)
        stage_state = (f"{n_finished} of {len(jobs)} jobs finished ({len(stage_log.failed_jobs)} failed), "
                       f"{n_running} running" if stage_index == current_stage_index
                       else f"{len(jobs)} jobs on {split_names}")
        print(f"stage {stage_log.stage_name}: {stage_state}, {n_saved} not started already saved; expected end "
              f"{datetime.datetime.fromtimestamp(stage_end_seconds):%Y-%m-%d %H:%M} "
              f"(in {format_duration(stage_end_seconds - now.timestamp())})")
    print(f"expected end of the run: {datetime.datetime.fromtimestamp(stage_end_seconds):%Y-%m-%d %H:%M} "
          f"(in {format_duration(stage_end_seconds - now.timestamp())}), then the summaries and the export")


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log_path", help="the output of run_updated_dataset_experiments.py or of run_ablation.py")
    parser.add_argument("--now", help=f"estimate as at this time ({TIME_FORMAT.replace('%', '')}): later lines are "
                                      "left out; default: the current time")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_arguments()
    run_estimate(arguments.log_path, datetime.datetime.strptime(arguments.now, TIME_FORMAT) if arguments.now
                 else datetime.datetime.now())
