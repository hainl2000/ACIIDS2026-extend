"""LDA-GARB (github.com/smiling199/LDA-GARB at b1b96d9) on our leaf splits.

    /opt/homebrew/anaconda3/envs/conda_garb/bin/python published_baselines/run_garb.py [split ...] [--seeds 0,1,2]
        [--folds 1,2]
      -> cache/published_baselines/garb/garb_<split>_seed<k>_fold<k>.{npz,json}

Environment conda_garb: the versions of the authors' README (numpy 1.23, pandas 2.1.4, scikit-learn 1.3.0,
xgboost 2.0.0) + optuna + torch (for the graph autoencoder port).

Pipeline (feature.py, main.py), on the fold's TRAINING graph:
  1. linear features: linear_feature.get_low_feature(64, 0.01, 1e-4, A) (their NMF, 1000 multiplicative updates, its own
     seed 99), imported unchanged from the verbatim copy; A = the training matrix (feature.py reads the full matrix).
  2. nonlinear features: their graph autoencoder (nonlinear_feature/: GNNMDA = GraphEncoder + BilinearDecoder, 64-d,
     one GraphSAGE layer, dropout 0.2, LeakyReLU slope 0.1, Adam learning rate 1e-3, weight decay 1e-3, 120 epochs x 10
     steps, Xavier(magnitude sqrt 2) initialisation, binary cross-entropy on the sample edges) is written for MXNet + DGL
     (no macOS arm64 build) and imports layers.GraphSageLayer, which the repository does not contain. Ported to
     PyTorch here; GraphSageLayer is the mean-aggregator layer of the GNNMDA / GAERF code it comes from: h_v' =
     Dropout(LeakyReLU(W [h_v | mean of h over v's sample-edge neighbours] + b)), one W per node type.
     Graph: diseases then lncRNAs, node features = the integrated similarities (utils.load_data reads inter_disease /
     inter_lncrna), edges = the training sample pairs (positives and as many negatives, both directions, each with its
     label), as utils.build_graph.
     Integrated similarity (recovered from their inter_*.csv files: exact to 1e-16): (F + GIP) / 2 where F != 0, else
     GIP; F = Chen et al. 2015 functional similarity of the training graph (lncRNAs) / Disease-Ontology semantic
     similarity (diseases), GIP from the training matrix.
  3. pair rows [NMF_l | GAE_l | NMF_d | GAE_d] (feature.py: rna_feature = [MF, nonlinear], disease likewise).
  4. classifier: main.robustxgb_binary (Optuna TPE seed 42, 10 trials, each the 5-fold stratified CV AUC of an
     XGBClassifier with their robust focal loss rfl_loss.RFLBinary; the best parameters refitted on all training rows),
     loaded verbatim from main.py (only its definitions: its module level runs their whole CV). Training rows: the
     split's training positives and uniform negatives (1:1, as main.py's samples), shuffled as main.py.
Protocol "paper": nothing chosen on test pairs (their Optuna search uses training rows only). Seeds: numpy (row shuffle)
and torch (autoencoder) from BASE_SEED + fold + 1000 * seed; NMF, Optuna and XGBoost keep their own fixed seeds.
OMP_NUM_THREADS (default 2) caps XGBoost's threads.
"""
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", os.environ.get("BASELINE_N_THREADS", "2"))
REPOSITORY_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPOSITORY_ROOT)

import numpy as np
import torch

import fold_arrays
import published_code
from fold_arrays import compute_gip_similarity, parse_run_arguments

METHOD_NAME = "garb"
BASE_SEED = 42
NMF_DIM, NMF_REGULARIZATION, NMF_THRESHOLD = 64, 0.01, 1e-4
AUTOENCODER_EMBEDDING_DIM = 64
AUTOENCODER_DROPOUT_RATE = 0.2
AUTOENCODER_LEAKY_RELU_SLOPE = 0.1
AUTOENCODER_LEARNING_RATE = 1e-3
AUTOENCODER_WEIGHT_DECAY = 1e-3
AUTOENCODER_EPOCHS = 120
AUTOENCODER_STEPS_PER_EPOCH = 10
MXNET_XAVIER_MAGNITUDE = np.sqrt(2.0)


def initialize_like_mxnet_xavier(weight):
    """mx.init.Xavier(magnitude=m) (uniform, factor 'avg'): bound sqrt(2 m / (fan_in + fan_out))."""
    torch.nn.init.xavier_uniform_(weight, gain=float(np.sqrt(MXNET_XAVIER_MAGNITUDE / 3.0)))


class GraphSageNodeUpdate(torch.nn.Module):
    """Dropout(LeakyReLU(W [h | mean neighbour h] + b)) of one node type."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(2 * AUTOENCODER_EMBEDDING_DIM, AUTOENCODER_EMBEDDING_DIM)
        initialize_like_mxnet_xavier(self.linear.weight)
        torch.nn.init.zeros_(self.linear.bias)
        self.dropout = torch.nn.Dropout(AUTOENCODER_DROPOUT_RATE)

    def forward(self, node_embeddings, mean_neighbour_embeddings):
        return self.dropout(torch.nn.functional.leaky_relu(
            self.linear(torch.cat([node_embeddings, mean_neighbour_embeddings], dim=1)), AUTOENCODER_LEAKY_RELU_SLOPE))


class SampleGraphAutoencoder(torch.nn.Module):
    """GNNMDA of nonlinear_feature/model.py: per-type input projection (Dense without bias + dropout), one GraphSAGE
    layer over the sample edges, bilinear decoder sigmoid((h_src W) . h_dst)."""

    def __init__(self, disease_feature_dim, lncrna_feature_dim, n_diseases):
        super().__init__()
        self.n_diseases = n_diseases
        self.disease_projection = torch.nn.Linear(disease_feature_dim, AUTOENCODER_EMBEDDING_DIM, bias=False)
        self.lncrna_projection = torch.nn.Linear(lncrna_feature_dim, AUTOENCODER_EMBEDDING_DIM, bias=False)
        for projection in (self.disease_projection, self.lncrna_projection):
            initialize_like_mxnet_xavier(projection.weight)
        self.input_dropout = torch.nn.Dropout(AUTOENCODER_DROPOUT_RATE)
        self.disease_update, self.lncrna_update = GraphSageNodeUpdate(), GraphSageNodeUpdate()
        self.bilinear_weight = torch.nn.Parameter(torch.empty(AUTOENCODER_EMBEDDING_DIM, AUTOENCODER_EMBEDDING_DIM))
        initialize_like_mxnet_xavier(self.bilinear_weight)

    def encode(self, disease_features, lncrna_features, mean_aggregation_matrix):
        node_embeddings = torch.cat([self.input_dropout(self.disease_projection(disease_features)),
                                     self.input_dropout(self.lncrna_projection(lncrna_features))])
        mean_neighbour_embeddings = mean_aggregation_matrix @ node_embeddings
        return torch.cat([
            self.disease_update(node_embeddings[:self.n_diseases], mean_neighbour_embeddings[:self.n_diseases]),
            self.lncrna_update(node_embeddings[self.n_diseases:], mean_neighbour_embeddings[self.n_diseases:])])

    def forward(self, disease_features, lncrna_features, mean_aggregation_matrix, source_nodes, destination_nodes):
        node_embeddings = self.encode(disease_features, lncrna_features, mean_aggregation_matrix)
        return torch.sigmoid(((node_embeddings[source_nodes] @ self.bilinear_weight)
                              * node_embeddings[destination_nodes]).sum(1))


def train_sample_graph_autoencoder(disease_features, lncrna_features, sample_lncrna_indices, sample_disease_indices,
                                   sample_labels, seed):
    """(lncrna_embeddings (n_lncrnas, 64), disease_embeddings (n_diseases, 64)) of nonlinear_feature/train.py."""
    torch.manual_seed(seed)
    n_diseases, n_lncrnas = len(disease_features), len(lncrna_features)
    lncrna_node_ids = sample_lncrna_indices + n_diseases
    source_nodes = torch.tensor(np.r_[sample_disease_indices, lncrna_node_ids])
    destination_nodes = torch.tensor(np.r_[lncrna_node_ids, sample_disease_indices])
    edge_labels = torch.tensor(np.r_[sample_labels, sample_labels], dtype=torch.float32)
    edge_counts = np.zeros((n_diseases + n_lncrnas, n_diseases + n_lncrnas))
    np.add.at(edge_counts, (destination_nodes.numpy(), source_nodes.numpy()), 1.0)
    mean_aggregation_matrix = torch.tensor(edge_counts / np.maximum(edge_counts.sum(1, keepdims=True), 1e-6),
                                           dtype=torch.float32)
    disease_feature_tensor = torch.tensor(disease_features, dtype=torch.float32)
    lncrna_feature_tensor = torch.tensor(lncrna_features, dtype=torch.float32)
    model = SampleGraphAutoencoder(disease_features.shape[1], lncrna_features.shape[1], n_diseases)
    optimizer = torch.optim.Adam(model.parameters(), lr=AUTOENCODER_LEARNING_RATE,
                                 weight_decay=AUTOENCODER_WEIGHT_DECAY)
    model.train()
    for _ in range(AUTOENCODER_EPOCHS * AUTOENCODER_STEPS_PER_EPOCH):
        edge_scores = model(disease_feature_tensor, lncrna_feature_tensor, mean_aggregation_matrix, source_nodes,
                            destination_nodes)
        loss = torch.nn.functional.binary_cross_entropy(edge_scores, edge_labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        node_embeddings = model.encode(disease_feature_tensor, lncrna_feature_tensor, mean_aggregation_matrix).numpy()
    return node_embeddings[n_diseases:].astype(np.float64), node_embeddings[:n_diseases].astype(np.float64)


def compute_garb_integrated_similarity(first_similarity, gip_similarity):
    """(F + GIP) / 2 where F != 0, else GIP (their inter_lncrna.csv / inter_disease.csv)."""
    return np.where(first_similarity != 0, (first_similarity + gip_similarity) / 2.0, gip_similarity)


def import_garb_definitions():
    """(get_low_feature, robustxgb_binary) of the verbatim copy."""
    code_dir = published_code.extract_published_code(METHOD_NAME)
    sys.path.insert(0, code_dir)
    import linear_feature
    main_definitions = published_code.load_definitions_from_script(
        f"{code_dir}/main.py", ["robustxgb_binary", "RobustXGBBinary"], {"__name__": "garb_main_definitions"})
    return linear_feature.get_low_feature, main_definitions["robustxgb_binary"]


def predict_garb_scores(fold_arrays_of_fold, seed, garb_definitions):
    """scores_by_set of one fold."""
    get_low_feature, robustxgb_binary = garb_definitions
    n_lncrnas = fold_arrays_of_fold["n_lncrnas"]
    training_adjacency = fold_arrays_of_fold["training_lncrna_disease_adjacency"]
    lncrna_nmf_features, disease_nmf_features = get_low_feature(NMF_DIM, NMF_REGULARIZATION, NMF_THRESHOLD,
                                                                training_adjacency.copy())
    integrated_lncrna_similarity = compute_garb_integrated_similarity(
        fold_arrays_of_fold["training_lncrna_functional_similarity"], compute_gip_similarity(training_adjacency))
    integrated_disease_similarity = compute_garb_integrated_similarity(
        fold_arrays_of_fold["disease_semantic_similarity"], compute_gip_similarity(training_adjacency.T))
    train_pairs = np.vstack([fold_arrays_of_fold["train_positive_pairs"],
                             fold_arrays_of_fold["train_uniform_negative_pairs"]])
    train_labels = np.r_[np.ones(len(fold_arrays_of_fold["train_positive_pairs"])),
                         np.zeros(len(fold_arrays_of_fold["train_uniform_negative_pairs"]))]
    train_lncrna_indices, train_disease_indices = fold_arrays.convert_pairs_to_indices(train_pairs, n_lncrnas)
    lncrna_embeddings, disease_embeddings = train_sample_graph_autoencoder(
        integrated_disease_similarity, integrated_lncrna_similarity, train_lncrna_indices, train_disease_indices,
        train_labels, seed)
    lncrna_features = np.hstack([lncrna_nmf_features, lncrna_embeddings])
    disease_features = np.hstack([disease_nmf_features, disease_embeddings])

    def build_pair_rows(pairs):
        lncrna_indices, disease_indices = fold_arrays.convert_pairs_to_indices(pairs, n_lncrnas)
        return np.hstack([lncrna_features[lncrna_indices], disease_features[disease_indices]])
    np.random.seed(seed)
    shuffled_rows = np.arange(len(train_pairs))
    np.random.shuffle(shuffled_rows)                      # main.py: np.random.shuffle(train_land)
    test_pairs = np.vstack([fold_arrays_of_fold[f"{name}_pairs"] for name in fold_arrays.TEST_SET_NAMES])
    test_labels = np.concatenate([fold_arrays_of_fold[f"{name}_labels"] for name in fold_arrays.TEST_SET_NAMES])
    test_scores = robustxgb_binary(build_pair_rows(train_pairs[shuffled_rows]), train_labels[shuffled_rows],
                                   build_pair_rows(test_pairs), test_labels)
    scores_by_set, start_row = {}, 0
    for test_set_name in fold_arrays.TEST_SET_NAMES:
        n_test_pairs = len(fold_arrays_of_fold[f"{test_set_name}_pairs"])
        scores_by_set[test_set_name] = test_scores[start_row:start_row + n_test_pairs]
        start_row += n_test_pairs
    return scores_by_set


def run_garb(split_names, seed_indices, fold_indices):
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    garb_definitions = import_garb_definitions()
    for split_name in split_names:
        for seed_index in seed_indices:
            for fold_index in fold_indices:
                if fold_arrays.is_fold_done(METHOD_NAME, split_name, seed_index, fold_index):
                    continue
                start_time = time.time()
                fold_arrays_of_fold = fold_arrays.load_fold_arrays(split_name, fold_index)
                scores_by_set = predict_garb_scores(fold_arrays_of_fold, BASE_SEED + fold_index + 1000 * seed_index,
                                                    garb_definitions)
                fold_arrays.save_fold_scores(METHOD_NAME, split_name, seed_index, fold_index, scores_by_set,
                                             fold_arrays_of_fold, {"protocol": "paper",
                                                                   "seconds": round(time.time() - start_time, 1)})


if __name__ == "__main__":
    run_garb(*parse_run_arguments())
