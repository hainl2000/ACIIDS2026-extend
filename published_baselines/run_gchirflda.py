"""GCHIRFLDA (Front. Genet. 13:995532, 2022; github.com/ydkvictory/GCHIRFLDA at b9be0ed, local clone in
../../lncRNA-disease/[2022]GCHIRFLDA/GCHIRFLDA) on our leaf splits, ported from the authors' R scripts to Python.

    python published_baselines/run_gchirflda.py [split ...] [--seeds 0,1,2] [--folds 1,2]   (project environment)
      -> cache/published_baselines/gchirflda/gchirflda_<split>_seed<k>_fold<k>.{npz,json}

The R scripts ("similarity fusion.R", "lncRNA_miRNA_disease data fusion.R", "Random forest classifier.R") need R with
ruta + keras + randomForest; the port follows them step by step, on the fold's TRAINING graph (their scripts read
fixed csv files computed on the full matrix):
  1. similarities: Jaccard coefficient (paper Eq. 1; the R scripts read it precomputed) and Gaussian interaction profile
     kernel (gamma' = 1) of the lncRNAs (rows of the training matrix) and of the diseases (columns); fused by the
     element-wise maximum ("similarity fusion.R").
  2. geometric complement: P = LM MD; P[i, j] / (row sum of LM[i] + column sum of MD[:, j]) when both are > 0, else
     P[i, j]; written into the zero cells of the training matrix ("data fusion.R").
  3. autoencoders (ruta: input -> dense(256, sigmoid) -> output(sigmoid), mean squared error, RMSprop, 50 epochs; keras
     defaults: batch 32, shuffled, glorot-uniform weights, RMSprop learning rate 1e-3, rho 0.9, epsilon 1e-7) on
     [complemented row | fused lncRNA similarity] and [complemented column | fused disease similarity]; the 256-unit
     codes are the features.
  4. pair rows [lncRNA code | disease code] for every pair, columns min-max normalised over all pairs.
  5. randomForest(ntree = 500, mtry = floor(sqrt(512)) = 22) on the training positives and as many negatives
     (here the split's training uniform negatives, 1:1), probability of class 1 = score.
Protocol "paper": no validation, nothing selected. Seeds: torch / numpy / forest from BASE_SEED + fold + 1000 * seed.
"""
import os
import sys
import time

REPOSITORY_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPOSITORY_ROOT)

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier

import fold_arrays
from fold_arrays import compute_gip_similarity, parse_run_arguments

METHOD_NAME = "gchirflda"
BASE_SEED = 42
AUTOENCODER_HIDDEN_DIM = 256
AUTOENCODER_EPOCHS = 50
AUTOENCODER_BATCH_SIZE = 32
RMSPROP_LEARNING_RATE = 1e-3
RANDOM_FOREST_N_TREES = 500
RANDOM_FOREST_MAX_FEATURES = int(np.floor(np.sqrt(2 * AUTOENCODER_HIDDEN_DIM)))


def compute_jaccard_similarity(profiles):
    """(n_rows, n_rows) Jaccard coefficient of the 0/1 rows of profiles; 0 when both rows are empty."""
    binary_profiles = (profiles > 0).astype(float)
    shared_counts = binary_profiles @ binary_profiles.T
    union_counts = binary_profiles.sum(1)[:, None] + binary_profiles.sum(1)[None, :] - shared_counts
    return np.divide(shared_counts, union_counts, out=np.zeros_like(shared_counts), where=union_counts > 0)


def compute_geometric_complement(training_lncrna_disease_adjacency, lncrna_mirna_adjacency, mirna_disease_adjacency):
    """(n_lncrnas, n_diseases): the training matrix with its zero cells filled by the normalised lncRNA-miRNA-disease
    path counts ("lncRNA_miRNA_disease data fusion.R")."""
    mirna_path_counts = lncrna_mirna_adjacency @ mirna_disease_adjacency
    lncrna_mirna_counts, mirna_disease_counts = lncrna_mirna_adjacency.sum(1), mirna_disease_adjacency.sum(0)
    normaliser = lncrna_mirna_counts[:, None] + mirna_disease_counts[None, :]
    is_normalised = (lncrna_mirna_counts[:, None] > 0) & (mirna_disease_counts[None, :] > 0)
    normalised_path_counts = np.where(is_normalised, mirna_path_counts / np.where(is_normalised, normaliser, 1.0),
                                      mirna_path_counts)
    return np.where(training_lncrna_disease_adjacency == 0, normalised_path_counts, training_lncrna_disease_adjacency)


class SigmoidAutoencoder(torch.nn.Module):
    """ruta's input() + dense(256, "sigmoid") + output("sigmoid") with keras' glorot-uniform weights and zero biases."""

    def __init__(self, input_dim):
        super().__init__()
        self.encoder_layer = torch.nn.Linear(input_dim, AUTOENCODER_HIDDEN_DIM)
        self.decoder_layer = torch.nn.Linear(AUTOENCODER_HIDDEN_DIM, input_dim)
        for layer in (self.encoder_layer, self.decoder_layer):
            torch.nn.init.xavier_uniform_(layer.weight)
            torch.nn.init.zeros_(layer.bias)

    def encode(self, inputs):
        return torch.sigmoid(self.encoder_layer(inputs))

    def forward(self, inputs):
        return torch.sigmoid(self.decoder_layer(self.encode(inputs)))


def train_autoencoder_codes(input_rows, seed):
    """(n_rows, 256) codes of a SigmoidAutoencoder trained as ruta::train(epochs = 50) with keras' defaults."""
    torch.manual_seed(seed)
    batch_order_rng = np.random.default_rng(seed)
    inputs = torch.tensor(input_rows, dtype=torch.float32)
    model = SigmoidAutoencoder(inputs.shape[1])
    optimizer = torch.optim.RMSprop(model.parameters(), lr=RMSPROP_LEARNING_RATE, alpha=0.9, eps=1e-7)
    for _ in range(AUTOENCODER_EPOCHS):
        row_order = batch_order_rng.permutation(len(inputs))
        for batch_start in range(0, len(inputs), AUTOENCODER_BATCH_SIZE):
            batch_inputs = inputs[row_order[batch_start:batch_start + AUTOENCODER_BATCH_SIZE]]
            loss = torch.nn.functional.mse_loss(model(batch_inputs), batch_inputs)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        return model.encode(inputs).numpy().astype(np.float64)


def predict_gchirflda_scores(fold_arrays_of_fold, seed):
    """scores_by_set of one fold (probability of an association for every test pair)."""
    n_lncrnas = fold_arrays_of_fold["n_lncrnas"]
    training_adjacency = fold_arrays_of_fold["training_lncrna_disease_adjacency"]
    fused_lncrna_similarity = np.maximum(compute_jaccard_similarity(training_adjacency),
                                         compute_gip_similarity(training_adjacency))
    fused_disease_similarity = np.maximum(compute_jaccard_similarity(training_adjacency.T),
                                          compute_gip_similarity(training_adjacency.T))
    complemented_adjacency = compute_geometric_complement(training_adjacency,
                                                          fold_arrays_of_fold["lncrna_mirna_adjacency"],
                                                          fold_arrays_of_fold["mirna_disease_adjacency"])
    lncrna_codes = train_autoencoder_codes(np.hstack([complemented_adjacency, fused_lncrna_similarity]), seed)
    disease_codes = train_autoencoder_codes(np.hstack([complemented_adjacency.T, fused_disease_similarity]), seed + 1)
    code_minimums = np.r_[lncrna_codes.min(0), disease_codes.min(0)]     # over all pairs = over all nodes
    code_ranges = np.r_[lncrna_codes.max(0), disease_codes.max(0)] - code_minimums
    code_ranges[code_ranges == 0] = 1.0                                   # R drops all-zero columns: no effect

    def build_pair_features(pairs):
        lncrna_indices, disease_indices = fold_arrays.convert_pairs_to_indices(pairs, n_lncrnas)
        return (np.hstack([lncrna_codes[lncrna_indices], disease_codes[disease_indices]]) - code_minimums) / code_ranges
    train_pairs = np.vstack([fold_arrays_of_fold["train_positive_pairs"],
                             fold_arrays_of_fold["train_uniform_negative_pairs"]])
    train_labels = np.r_[np.ones(len(fold_arrays_of_fold["train_positive_pairs"])),
                         np.zeros(len(fold_arrays_of_fold["train_uniform_negative_pairs"]))]
    random_forest = RandomForestClassifier(n_estimators=RANDOM_FOREST_N_TREES, max_features=RANDOM_FOREST_MAX_FEATURES,
                                           n_jobs=int(os.environ.get("BASELINE_N_THREADS", "1")), random_state=seed)
    random_forest.fit(build_pair_features(train_pairs), train_labels)
    return {test_set_name: random_forest.predict_proba(build_pair_features(
        fold_arrays_of_fold[f"{test_set_name}_pairs"]))[:, 1] for test_set_name in fold_arrays.TEST_SET_NAMES}


def run_gchirflda(split_names, seed_indices, fold_indices):
    torch.set_num_threads(1)
    for split_name in split_names:
        for seed_index in seed_indices:
            for fold_index in fold_indices:
                if fold_arrays.is_fold_done(METHOD_NAME, split_name, seed_index, fold_index):
                    continue
                start_time = time.time()
                fold_arrays_of_fold = fold_arrays.load_fold_arrays(split_name, fold_index)
                seed = BASE_SEED + fold_index + 1000 * seed_index
                scores_by_set = predict_gchirflda_scores(fold_arrays_of_fold, seed)
                fold_arrays.save_fold_scores(METHOD_NAME, split_name, seed_index, fold_index, scores_by_set,
                                             fold_arrays_of_fold, {"protocol": "paper", "seconds":
                                                                   round(time.time() - start_time, 1)})


if __name__ == "__main__":
    run_gchirflda(*parse_run_arguments())
