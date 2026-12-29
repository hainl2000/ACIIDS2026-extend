"""GLALDA (Ma et al., IEEE TCBB 2026) through the old repo's runner (../ACIIDS2026/experiments/run_glalda.py; its
docstring lists what is supplied to run the authors' scripts/train_eval.py unmodified), with the test scores saved
(old_repo_baselines.py), without editing the old repo.

    /opt/homebrew/anaconda3/bin/python published_baselines/run_old_repo_glalda.py <split> <paper|val> <seed> [fold index]
                                                                                  [--epoch-patience N]
      -> ../ACIIDS2026/cache/glalda_runs/data_<split>_<protocol>/   the runner's inputs (built when missing)
         ../ACIIDS2026/logs/glalda/<split>_<protocol>_s<seed>_f<fold>.json        AUC / AUPR, as the old runner writes them
         cache/published_baselines/glalda_<paper|validation>/glalda_<...>_<split>_seed<k>_fold<k>.{npz,json}
      Without a fold index, each fold whose scores are not saved yet runs in its own process, one after another
      (run_glalda.run imports their train_eval.py, and the model module it loads stays in sys.modules: one fold per
      process).

Base conda env (DGL 2.2), as the old runner. GLALDA's code hard-codes Fu's sizes; on another split the runner uses a
copy with only the size literals replaced (../ACIIDS2026/logs/glalda/sizes_<split>.diff).
Scores: in every epoch the runner's selection_auc scores each evaluation set (paper: U, D, H, MIX; val: also val) on the
pairs of data.fold_sets (positives, then negatives) and calls run_glalda.aupr(labels, scores) once per set, in that
order; after training it calls aupr once per test set on the degree rule. The hook wraps run_glalda.aupr and records
its arguments. run() keeps the first epoch with the best selection AUC (paper: test U, as the original code; val:
validation) and writes its number as chosen_epoch; the scores of that epoch are saved.

Speed (results unchanged): every forward of their model computes methods.laplacian_positional_encoding on the graph of
the fold's adjacency, a dense eigendecomposition (scipy eigh) of the N x N normalised Laplacian on the CPU, twice per
epoch (training and evaluation forward) for 999 epochs, although the adjacency, and so the result, never changes. The
hook computes it once per graph and returns a copy of the stored result afterwards (install_positional_encoding_cache;
the function reads only the graph's edges). --without-positional-encoding-cache runs the original calls; checked: the
recorded scores of the first epochs are identical bit for bit with and without the cache.

--epoch-patience N stops a fold after N epochs in a row whose selection AUC is below the best so far, instead of
their fixed 999 (install_epoch_patience). This is a deviation from the authors' code, at the user's request
(2026-12-19), and it can only lower GLALDA's reported numbers: on dataset1_v2026_leaf fold 1, patience 10 keeps epoch 6
(test U 0.9123) while 999 epochs reach 0.9325 at epoch 108. The rule is HGC-GAN's, from its own code (cache/hgcgan_orig/
train.py: a counter decreases on every epoch strictly below the best and resets otherwise; break at -10), so both
baselines stop the same way. chosen_epoch stays the first best epoch among those run.
"""
import builtins
import hashlib
import importlib
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import fold_arrays
import old_repo_baselines

SCORE_METHOD_NAME_BY_PROTOCOL = {"paper": "glalda_paper", "val": "glalda_validation"}
EVALUATION_SET_LABELS_BY_PROTOCOL = {"paper": ("U", "D", "H", "MIX"), "val": ("val", "U", "D", "H", "MIX")}
SELECTION_SET_LABEL_BY_PROTOCOL = {"paper": "U", "val": "val"}   # run_glalda.run's `sel`
TRAINING_EPOCH_RANGE_ARGUMENTS = (1, 1000)   # their train_eval.main: `for epoch in range(1, 1000)`


def keep_torch_device(torch_module):
    """Stand-in for glalda_published.install_cpu_device on a CUDA machine: torch.device is left as it is, so their
    train_eval.py runs on the cuda:0 it asks for."""


def load_glalda_runner(method_name):
    """run_glalda from the old repo, with the test-negative scheme and output folders of the environment
    (old_repo_baselines.install_test_negative_scheme, redirect_old_runner_outputs) and, when ACIIDS_BASELINE_DEVICE
    asks for CUDA, without the runner's CUDA -> CPU replacement of torch.device."""
    os.chdir(old_repo_baselines.OLD_REPO_DIR)
    glalda_runner = old_repo_baselines.load_old_repo_script("run_glalda")
    old_repo_baselines.install_test_negative_scheme()
    old_repo_baselines.redirect_old_runner_outputs(glalda_runner, method_name, ["LOGS", "RUNS"])
    if old_repo_baselines.is_cuda_requested():
        glalda_runner.install_cpu_device = keep_torch_device
    return glalda_runner


def install_score_recorder(glalda_runner, aupr_calls):
    """Wrap run_glalda.aupr so that each call appends (labels, scores) to aupr_calls."""
    original_aupr = glalda_runner.aupr

    def recording_aupr(labels, scores):
        aupr_calls.append((np.asarray(labels, dtype=np.float64).copy(), np.asarray(scores, dtype=np.float64).copy()))
        return original_aupr(labels, scores)
    glalda_runner.aupr = recording_aupr


def install_positional_encoding_cache(glalda_runner, split_name):
    """Import their model module from the split's code folder (run_glalda.code_dir; run() then finds it in sys.modules
    and checks that it comes from that folder) and replace its laplacian_positional_encoding by a version that computes
    the encoding once per (graph edges, dim) and returns a copy of the stored tensor afterwards."""
    code_dir = glalda_runner.code_dir(split_name)
    for import_dir in (f"{code_dir}/src/layers", f"{code_dir}/src"):
        sys.path.insert(0, import_dir)
    glalda_model_module = importlib.import_module("model")
    assert os.path.realpath(os.path.dirname(glalda_model_module.__file__)) == os.path.realpath(f"{code_dir}/src")
    original_positional_encoding = glalda_model_module.laplacian_positional_encoding
    positional_encodings_by_graph_key = {}

    def cached_laplacian_positional_encoding(graph, dim):
        source_node_ids, destination_node_ids = graph.edges()
        edge_hash = hashlib.sha1(np.ascontiguousarray(source_node_ids.cpu().numpy()).tobytes())
        edge_hash.update(np.ascontiguousarray(destination_node_ids.cpu().numpy()).tobytes())
        graph_key = (graph.num_nodes(), dim, edge_hash.hexdigest())
        if graph_key not in positional_encodings_by_graph_key:
            positional_encodings_by_graph_key[graph_key] = original_positional_encoding(graph, dim)
        return positional_encodings_by_graph_key[graph_key].clone()
    glalda_model_module.laplacian_positional_encoding = cached_laplacian_positional_encoding


def install_old_repo_working_directory(glalda_runner):
    """run_glalda.run chdirs into the fold's own run directory before training and then, to write the result, calls
    sizes(), which reads our_dataset/<split>/ through relative paths and fails there. (No GLALDA fold had been run to
    its end before: ../ACIIDS2026/logs/glalda/ held no result.) The wrapper runs the call in the old repo's directory."""
    original_sizes = glalda_runner.sizes

    def sizes_in_old_repo_directory(split_name):
        run_directory = os.getcwd()
        os.chdir(old_repo_baselines.OLD_REPO_DIR)
        try:
            return original_sizes(split_name)
        finally:
            os.chdir(run_directory)
    glalda_runner.sizes = sizes_in_old_repo_directory


def install_epoch_patience(aupr_calls, protocol, epoch_patience):
    """Make their training loop stop after epoch_patience epochs in a row whose selection AUC is below the best so far,
    HGC-GAN's rule. Their `for epoch in range(1, 1000)` reads `range` in the train_eval module's namespace, so a name of
    that module is replaced, through importlib.util.module_from_spec, which run_glalda.run calls to load it: for that
    one module, and for that one call of range, it yields epoch numbers and stops early; every other call of range is
    the builtin. The selection AUC of an epoch is recomputed from the arguments run_glalda.run's selection_auc passed
    to aupr (the same labels and scores it took the AUC of)."""
    from sklearn.metrics import roc_auc_score
    evaluation_set_labels = EVALUATION_SET_LABELS_BY_PROTOCOL[protocol]
    selection_call_index = evaluation_set_labels.index(SELECTION_SET_LABEL_BY_PROTOCOL[protocol])

    def epoch_numbers_until_patience(*range_arguments):
        if range_arguments != TRAINING_EPOCH_RANGE_ARGUMENTS:
            return builtins.range(*range_arguments)

        def epoch_numbers():
            best_selection_auc, epochs_below_best = -np.inf, 0
            for epoch_number in builtins.range(*range_arguments):
                yield epoch_number                      # their epoch runs here and records its calls of aupr
                labels, scores = aupr_calls[(epoch_number - 1) * len(evaluation_set_labels) + selection_call_index]
                selection_auc = roc_auc_score(labels, scores)
                epochs_below_best = epochs_below_best + 1 if selection_auc < best_selection_auc else 0
                best_selection_auc = max(best_selection_auc, selection_auc)
                if epochs_below_best >= epoch_patience:
                    print(f"  early stop after epoch {epoch_number}: {epoch_patience} epochs below the best "
                          f"selection AUC {best_selection_auc:.4f}", flush=True)
                    return
        return epoch_numbers()

    original_module_from_spec = importlib.util.module_from_spec

    def module_from_spec_with_epoch_patience(module_spec):
        loaded_module = original_module_from_spec(module_spec)
        if module_spec.name == "train_eval":
            loaded_module.range = epoch_numbers_until_patience
        return loaded_module
    importlib.util.module_from_spec = module_from_spec_with_epoch_patience
    return original_module_from_spec


def run_glalda_fold_with_scores(split_name, protocol, seed_index, fold_index, use_positional_encoding_cache=True,
                                epoch_patience=None):
    """run_glalda.run of one fold, then the scores of its chosen epoch saved."""
    method_name = SCORE_METHOD_NAME_BY_PROTOCOL[protocol]
    glalda_runner = load_glalda_runner(method_name)
    result_path = os.path.abspath(f"{glalda_runner.LOGS}/{split_name}_{protocol}_s{seed_index}_f{fold_index}.json")
    old_repo_baselines.back_up_old_repo_result(result_path)
    aupr_calls = []
    install_score_recorder(glalda_runner, aupr_calls)
    install_old_repo_working_directory(glalda_runner)
    if use_positional_encoding_cache:
        install_positional_encoding_cache(glalda_runner, split_name)
    original_module_from_spec = install_epoch_patience(aupr_calls, protocol, epoch_patience) if epoch_patience else None
    try:
        glalda_runner.run(split_name, protocol, seed_index, fold_index)
    finally:
        if original_module_from_spec is not None:
            importlib.util.module_from_spec = original_module_from_spec
    fold_record = old_repo_baselines.load_old_repo_result(result_path)["fold"]
    evaluation_set_labels = EVALUATION_SET_LABELS_BY_PROTOCOL[protocol]
    n_test_sets = len(fold_arrays.TEST_SET_NAMES)
    assert fold_record["fold"] == fold_index + 1
    assert len(aupr_calls) == fold_record["epochs_run"] * len(evaluation_set_labels) + n_test_sets
    evaluation_sets = np.load(f"{glalda_runner.RUNS}/data_{split_name}_{protocol}/ours/dataset1/"
                              f"eval_sets_{fold_index}.npz")
    fold_inputs = fold_arrays.load_fold_arrays(split_name, fold_index)
    first_call_index = (fold_record["chosen_epoch"] - 1) * len(evaluation_set_labels)
    scores_by_set = {}
    for test_set_name in fold_arrays.TEST_SET_NAMES:
        paper_label = fold_arrays.PAPER_LABEL_BY_TEST_SET[test_set_name]
        positive_pairs, negative_pairs = evaluation_sets[f"{paper_label}_pos"], evaluation_sets[f"{paper_label}_neg"]
        old_repo_baselines.check_pairs_match_fold_inputs(fold_inputs, test_set_name, positive_pairs, negative_pairs)
        labels, scores = aupr_calls[first_call_index + evaluation_set_labels.index(paper_label)]
        assert np.array_equal(labels, fold_inputs[f"{test_set_name}_labels"])
        scores_by_set[test_set_name] = scores
    old_repo_baselines.save_old_repo_fold_scores(
        method_name, split_name, seed_index, fold_index, scores_by_set, fold_record,
        {"protocol": protocol, "chosen_epoch": fold_record["chosen_epoch"], "epochs_run": fold_record["epochs_run"],
         "seconds": fold_record["seconds"], "use_positional_encoding_cache": use_positional_encoding_cache,
         "epoch_patience": epoch_patience,
         "old_repo_result": os.path.relpath(result_path, old_repo_baselines.OLD_REPO_DIR)})


def build_glalda_inputs_if_missing(split_name, protocol):
    """The split's inputs (every fold's), built once: under a file lock, so that the folds run as parallel processes
    (run_ablation.py) wait for the one that builds them instead of building them at the same time. Then the split's
    copy of their code (run_glalda.code_dir), written under old_repo_baselines.hold_code_preparation_lock, so that the
    later calls of code_dir (install_positional_encoding_cache, run) find it complete."""
    import fcntl
    glalda_runner = load_glalda_runner(SCORE_METHOD_NAME_BY_PROTOCOL[protocol])
    os.makedirs(glalda_runner.RUNS, exist_ok=True)
    with open(f"{glalda_runner.RUNS}/build_{split_name}_{protocol}.lock", "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        if not os.path.exists(f"{glalda_runner.RUNS}/data_{split_name}_{protocol}/ours/dataset1/A_4.npy"):
            glalda_runner.build(split_name, protocol)
    with old_repo_baselines.hold_code_preparation_lock():
        glalda_runner.code_dir(split_name)


if __name__ == "__main__":
    use_positional_encoding_cache = "--without-positional-encoding-cache" not in sys.argv
    epoch_patience = next((int(argument.split("=", 1)[1]) for argument in sys.argv[1:]
                           if argument.startswith("--epoch-patience=")), None)
    positional_arguments = [argument for argument in sys.argv[1:] if not argument.startswith("--")]
    split_name, protocol, seed_index = positional_arguments[0], positional_arguments[1], int(positional_arguments[2])
    if len(positional_arguments) > 3:
        fold_index = int(positional_arguments[3])
        if not fold_arrays.is_fold_done(SCORE_METHOD_NAME_BY_PROTOCOL[protocol], split_name, seed_index,
                                        fold_index):
            build_glalda_inputs_if_missing(split_name, protocol)   # a scheme's inputs (test pairs) are its own
            run_glalda_fold_with_scores(split_name, protocol, seed_index, fold_index,
                                        use_positional_encoding_cache, epoch_patience)
    else:
        build_glalda_inputs_if_missing(split_name, protocol)
        for fold_index in range(fold_arrays.N_FOLDS):
            if not fold_arrays.is_fold_done(SCORE_METHOD_NAME_BY_PROTOCOL[protocol], split_name, seed_index,
                                            fold_index):
                subprocess.run([sys.executable, os.path.abspath(__file__), split_name, protocol, str(seed_index),
                                str(fold_index)] + [argument for argument in sys.argv[1:] if argument.startswith("--")],
                               check=True)
        print(f"{SCORE_METHOD_NAME_BY_PROTOCOL[protocol]} {split_name} seed{seed_index}: done", flush=True)
