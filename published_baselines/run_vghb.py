"""LDA-VGHB (Peng et al., Brief. Bioinform. 25:bbad466, 2024; github.com/plhhnu/LDA-VGHB at df107e8) on our leaf
splits, in two steps and two environments (TensorFlow has no macOS x86_64 build that runs under Rosetta, and the
classifier library has no macOS arm64 build):

    /opt/homebrew/anaconda3/envs/conda_vghb_vgae/bin/python published_baselines/run_vghb.py features [split ...]
        [--seeds 0,1,2] [--folds 1,2]          (arm64: TensorFlow 2.16, tf.compat.v1 as the code)
      -> cache/published_baselines/vghb_features/vghb_features_<split>_seed<k>_fold<k>.npz
    DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/anaconda3/envs/conda_vghb/lib \\
    /opt/homebrew/anaconda3/envs/conda_vghb/bin/python published_baselines/run_vghb.py classify [split ...] ...
                                               (x86_64 under Rosetta: snapml 1.17.2, the library behind pai4sk)
      -> cache/published_baselines/vghb/vghb_<split>_seed<k>_fold<k>.{npz,json}

Pipeline of the repository (main.py reads data32.csv: rows [lncRNA SVD 32 | lncRNA VGAE 32 | disease SVD 32 |
disease VGAE 32 | label], checked against rna32_feature.npy, disease32_feature.npy and data32.csv), on the fold's
TRAINING graph:
  1. SVD: svd_feature/matrix_svd.py run as published (runpy) with pca_dim = 32 (the released script has 5, data32.csv
     uses 32: a copy matrix_svd_k32.py differs in that line only); pd.read_excel returns the training matrix (their
     shipped features are the SVD of the FULL matrix, test links included: |U| equals svds(k=32) of label.csv), np.save
     hands U and V over.
  2. VGAE: nonlinear_feature/VGAE.py run as published (runpy, one fold per process: it defines absl flags) with
     --hidden2=32; pd.read_excel returns the training matrix (node features = its rows / columns), pd.read_csv returns
     the integrated similarities S = 0.5 F + 0.5 GIP (paper Eqs. 3, 5; alpha = 0.5 recovered exactly from their
     inter_*.csv files), F = Chen et al. 2015 functional similarity of the training graph (lncRNAs) / Disease-Ontology
     semantic similarity (diseases), GIP of the training matrix; np.save hands the latent z over.
     TensorFlow graph seed and numpy seed: BASE_SEED + fold + 1000 * seed (the code sets none).
  3. classifier: pai4sk.BoostingMachine(objective='logloss', num_round=1000, use_gpu=False, learning_rate=0.001,
     min_max_depth=1, max_max_depth=25, subsample=0.8) of main.py = snapml.BoostingMachineClassifier with the same
     values (the classifier's objective is logloss), random_state = the seed; trained on the split's training positives
     and uniform negatives (1:1, as main.py), rows shuffled as main.py.
Protocol "paper": nothing selected.
"""
import os
import runpy
import subprocess
import sys
import time

REPOSITORY_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPOSITORY_ROOT)

import numpy as np

import fold_arrays
import published_code
from fold_arrays import compute_gip_similarity, parse_run_arguments

METHOD_NAME = "vghb"
BASE_SEED = 42
SVD_DIM = 32
VGAE_LATENT_DIM = 32
SIMILARITY_WEIGHT = 0.5
FEATURE_DIR = f"{fold_arrays.RESULT_CACHE_DIR}/vghb_features"
BOOSTING_PARAMS = {"num_round": 1000, "use_gpu": False, "learning_rate": 0.001, "min_max_depth": 1,
                   "max_max_depth": 25, "subsample": 0.8}


def build_feature_path(split_name, seed_index, fold_index):
    return f"{FEATURE_DIR}/vghb_features_{split_name}_seed{seed_index}_fold{fold_index + 1}.npz"


def prepare_vghb_code():
    """Verbatim copy, plus svd_feature/matrix_svd_k32.py (pca_dim = 32) and its diff."""
    code_dir = published_code.extract_published_code(METHOD_NAME)
    k32_script_path = f"{code_dir}/svd_feature/matrix_svd_k32.py"
    if not os.path.exists(k32_script_path):
        with open(f"{code_dir}/svd_feature/matrix_svd.py", newline="") as script_file:
            script_text = script_file.read()
        assert script_text.count("pca_dim = 5\n") == 1
        with open(k32_script_path, "w", newline="") as script_file:
            script_file.write(script_text.replace("pca_dim = 5\n", f"pca_dim = {SVD_DIM}\n"))
        svd_diff = subprocess.run(["diff", "-u", "matrix_svd.py", "matrix_svd_k32.py"], cwd=f"{code_dir}/svd_feature",
                                  capture_output=True, text=True).stdout
        with open(f"{code_dir}/svd_feature/matrix_svd_k32.diff", "w") as diff_file:
            diff_file.write(svd_diff)
    return code_dir


def run_script_with_replaced_attributes(script_path, replaced_attributes, command_line=None):
    """runpy one of their scripts as __main__ with module attributes replaced [(module, name, value)] and, optionally,
    sys.argv; everything is restored afterwards."""
    saved_attributes = [(module, name, getattr(module, name)) for module, name, _ in replaced_attributes]
    saved_command_line = sys.argv
    for module, name, value in replaced_attributes:
        setattr(module, name, value)
    if command_line is not None:
        sys.argv = command_line
    try:
        runpy.run_path(script_path, run_name="__main__")
    finally:
        for module, name, value in saved_attributes:
            setattr(module, name, value)
        sys.argv = saved_command_line


def compute_vghb_features(split_name, seed_index, fold_index):
    """Steps 1-2 for one fold (one process): writes build_feature_path."""
    import pandas as pd
    import tensorflow as tf
    code_dir = prepare_vghb_code()
    fold_arrays_of_fold = fold_arrays.load_fold_arrays(split_name, fold_index)
    seed = BASE_SEED + fold_index + 1000 * seed_index
    training_adjacency = fold_arrays_of_fold["training_lncrna_disease_adjacency"]
    lncrna_similarity = (SIMILARITY_WEIGHT * fold_arrays_of_fold["training_lncrna_functional_similarity"]
                         + (1 - SIMILARITY_WEIGHT) * compute_gip_similarity(training_adjacency))
    disease_similarity = (SIMILARITY_WEIGHT * fold_arrays_of_fold["disease_semantic_similarity"]
                          + (1 - SIMILARITY_WEIGHT) * compute_gip_similarity(training_adjacency.T))
    saved_arrays = {}

    def read_training_matrix(*_, **__):
        return pd.DataFrame(training_adjacency.copy())

    def read_integrated_similarity(path, *_, **__):
        return pd.DataFrame(lncrna_similarity.copy() if "lncrna" in os.path.basename(str(path))
                            else disease_similarity.copy())

    def keep_saved_array(path, array, *_, **__):
        saved_arrays[os.path.basename(str(path))] = np.asarray(array)
    np.random.seed(seed)
    run_script_with_replaced_attributes(f"{code_dir}/svd_feature/matrix_svd_k32.py",
                                        [(pd, "read_excel", read_training_matrix), (np, "save", keep_saved_array)])
    sys.path.insert(0, f"{code_dir}/nonlinear_feature")
    tf.compat.v1.disable_eager_execution()
    tf.compat.v1.reset_default_graph()
    tf.compat.v1.set_random_seed(seed)
    np.random.seed(seed)
    run_script_with_replaced_attributes(
        f"{code_dir}/nonlinear_feature/VGAE.py",
        [(pd, "read_excel", read_training_matrix), (pd, "read_csv", read_integrated_similarity),
         (np, "save", keep_saved_array)],
        command_line=["VGAE.py", f"--hidden2={VGAE_LATENT_DIM}"])
    lncrna_svd_features, disease_svd_features = saved_arrays["r5_feature.npy"], saved_arrays["d5_feature.npy"]
    lncrna_vgae_features, disease_vgae_features = saved_arrays["r5_vfeature.npy"], saved_arrays["d5_vfeature.npy"]
    assert lncrna_svd_features.shape[1] == SVD_DIM and lncrna_vgae_features.shape[1] == VGAE_LATENT_DIM
    os.makedirs(FEATURE_DIR, exist_ok=True)
    np.savez(build_feature_path(split_name, seed_index, fold_index),
             lncrna_features=np.hstack([lncrna_svd_features, lncrna_vgae_features]),
             disease_features=np.hstack([disease_svd_features, disease_vgae_features]))


def run_vghb_feature_step(split_names, seed_indices, fold_indices):
    """One process per fold (VGAE.py defines absl flags at module level)."""
    for split_name in split_names:
        for seed_index in seed_indices:
            for fold_index in fold_indices:
                if os.path.exists(build_feature_path(split_name, seed_index, fold_index)):
                    continue
                start_time = time.time()
                completed_process = subprocess.run(
                    [sys.executable, os.path.abspath(__file__), "features-of-one-fold", split_name, str(seed_index),
                     str(fold_index)], capture_output=True, text=True)
                assert completed_process.returncode == 0, completed_process.stderr[-3000:]
                print(f"vghb features {split_name} seed{seed_index} fold{fold_index + 1}: "
                      f"{time.time() - start_time:.0f} s", flush=True)


def run_vghb_classifier_step(split_names, seed_indices, fold_indices):
    from snapml import BoostingMachineClassifier
    for split_name in split_names:
        for seed_index in seed_indices:
            for fold_index in fold_indices:
                if fold_arrays.is_fold_done(METHOD_NAME, split_name, seed_index, fold_index):
                    continue
                start_time = time.time()
                fold_arrays_of_fold = fold_arrays.load_fold_arrays(split_name, fold_index)
                n_lncrnas = fold_arrays_of_fold["n_lncrnas"]
                with np.load(build_feature_path(split_name, seed_index, fold_index)) as feature_file:
                    lncrna_features, disease_features = feature_file["lncrna_features"], feature_file["disease_features"]

                def build_pair_rows(pairs):
                    lncrna_indices, disease_indices = fold_arrays.convert_pairs_to_indices(pairs, n_lncrnas)
                    return np.hstack([lncrna_features[lncrna_indices], disease_features[disease_indices]])
                seed = BASE_SEED + fold_index + 1000 * seed_index
                train_pairs = np.vstack([fold_arrays_of_fold["train_positive_pairs"],
                                         fold_arrays_of_fold["train_uniform_negative_pairs"]])
                train_labels = np.r_[np.ones(len(fold_arrays_of_fold["train_positive_pairs"])),
                                     np.zeros(len(fold_arrays_of_fold["train_uniform_negative_pairs"]))]
                np.random.seed(seed)
                shuffled_rows = np.arange(len(train_pairs))
                np.random.shuffle(shuffled_rows)            # main.py: np.random.shuffle(train_land)
                classifier = BoostingMachineClassifier(**BOOSTING_PARAMS, random_state=seed,
                                                       n_jobs=int(os.environ.get("BASELINE_N_THREADS", "2")))
                classifier.fit(build_pair_rows(train_pairs[shuffled_rows]), train_labels[shuffled_rows])
                scores_by_set = {test_set_name: classifier.predict_proba(build_pair_rows(
                    fold_arrays_of_fold[f"{test_set_name}_pairs"]))[:, 1] for test_set_name in fold_arrays.TEST_SET_NAMES}
                fold_arrays.save_fold_scores(METHOD_NAME, split_name, seed_index, fold_index, scores_by_set,
                                             fold_arrays_of_fold, {"protocol": "paper",
                                                                   "seconds": round(time.time() - start_time, 1)})


if __name__ == "__main__":
    step_name = sys.argv.pop(1)
    if step_name == "features-of-one-fold":
        compute_vghb_features(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
    elif step_name == "features":
        run_vghb_feature_step(*parse_run_arguments())
    elif step_name == "classify":
        run_vghb_classifier_step(*parse_run_arguments())
    else:
        raise SystemExit(f"unknown step {step_name}: features or classify")
