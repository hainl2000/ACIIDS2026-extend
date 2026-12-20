"""MVIGCN (Zhang et al., Front. Genet. 16:1568270, 2025) on our leaf splits. No code was released: this is our
implementation of the paper and its Supplementary file 1 (../../lncRNA-disease/[2025]MVIGCN/).

    python published_baselines/run_mvigcn.py [split ...] [--seeds 0,1,2] [--folds 1,2]   (project environment)
      -> cache/published_baselines/mvigcn/mvigcn_<split>_seed<k>_fold<k>.{npz,json}

From the paper (equation numbers of the paper "P" and of the supplement "S"), on the fold's TRAINING graph LD:
  similarities   LGIP, DGIP: Gaussian interaction profile kernels, gamma' = 1 (S10-S13); LCOS, DCOS: cosine of the rows /
                 columns of LD (S14-S15); LGCS = 0.1 LGIP + 0.9 LCOS, DGCS = 0.2 DGIP + 0.8 DCOS (S16-S17);
                 LS = LFS where LFS != 0 else LGCS, DS = DSS where DSS != 0 else DGCS (S18-S19), with LFS the Chen et al.
                 2015 functional similarity of the training graph and DSS the Disease-Ontology semantic similarity.
  views          net1: A1 = [[I, LM, 0], [LM^T, I, MD], [0, MD^T, I]] on lncRNAs, miRNAs, diseases (S4);
                 net2: A2 = F1 = [[LS, LD], [LD^T, DS]] on lncRNAs and diseases (P1, S20). Input features F1 (P1).
  encoder        per view GCN -> GAT -> GCN (P13-P14): GCN X' = ReLU(D^-1/2 (A + I) D^-1/2 X W + B) (P9); GAT
                 e_ij = (W_t h_j)^T tanh(W_t h_i + b), softmax over the neighbours of i (non-zero A + I), h'_i =
                 ReLU(sum_j alpha_ij h_j) (P10-P12). Y = [H3_net1 | H3_net2] on the lncRNA and disease nodes (P15).
  decoder        LD' = sigmoid(Y_l W_l (Y_d W_d)^T) (P16; "probability matrix").
  loss           alpha ||Omega_P o (LD' - LD)||^2 + (1 - alpha) ||Omega_N o (LD' - LD)||^2 + gamma ||theta||^2 (P18, P20,
                 P21), Adam. Omega_P = training positives, Omega_N = every other cell except the fold's test pairs (the
                 paper trains on the four other fifths of all cells).
Choices the paper leaves open (fixed in advance, no validation, nothing chosen on test pairs):
  * alpha: Eq. P19 prints sum(Omega_P) / sum(Omega_P + Omega_N), which gives the positives the SMALL weight, while the
    text says "a greater weight is allocated to the loss of positive samples"; we follow the text:
    alpha = |Omega_N| / (|Omega_P| + |Omega_N|) (both classes get the same total weight).
  * miRNA nodes of net1 have no rows in F1: their input features are zeros.
  * sizes and training: GCN 256 -> GAT 256 -> GCN 128 per view (l1 = l2 = 128), r = 64, Adam learning rate 1e-3,
    gamma = 1e-3, 300 full-batch epochs, no dropout; Xavier-uniform weights, zero biases.
Seeds: torch from BASE_SEED + fold + 1000 * seed.
"""
import os
import sys
import time

REPOSITORY_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPOSITORY_ROOT)

import numpy as np
import torch

import fold_arrays
from fold_arrays import compute_gip_similarity, parse_run_arguments

METHOD_NAME = "mvigcn"
BASE_SEED = 42
LNCRNA_GIP_WEIGHT, LNCRNA_COSINE_WEIGHT = 0.1, 0.9
DISEASE_GIP_WEIGHT, DISEASE_COSINE_WEIGHT = 0.2, 0.8
GCN_HIDDEN_DIM = 256
GAT_DIM = 256
VIEW_OUTPUT_DIM = 128
DECODER_DIM = 64
LEARNING_RATE = 1e-3
REGULARIZATION_WEIGHT = 1e-3
TRAINING_EPOCHS = 300


def compute_cosine_similarity(profiles):
    """(n_rows, n_rows) cosine similarity of the rows; 0 for an empty row."""
    row_norms = np.linalg.norm(profiles, axis=1)
    norm_products = row_norms[:, None] * row_norms[None, :]
    return np.divide(profiles @ profiles.T, norm_products, out=np.zeros((len(profiles), len(profiles))),
                     where=norm_products > 0)


def build_mvigcn_views(fold_arrays_of_fold):
    """(input_features (N, N), net1_adjacency (n_lncrnas + n_mirnas + n_diseases, same), net2_adjacency (N, N)),
    N = n_lncrnas + n_diseases (supplement S4, S16-S20)."""
    training_adjacency = fold_arrays_of_fold["training_lncrna_disease_adjacency"]
    lncrna_mirna_adjacency = fold_arrays_of_fold["lncrna_mirna_adjacency"]
    mirna_disease_adjacency = fold_arrays_of_fold["mirna_disease_adjacency"]
    n_lncrnas, n_diseases = training_adjacency.shape
    n_mirnas = lncrna_mirna_adjacency.shape[1]
    lncrna_vector_similarity = (LNCRNA_GIP_WEIGHT * compute_gip_similarity(training_adjacency)
                                + LNCRNA_COSINE_WEIGHT * compute_cosine_similarity(training_adjacency))
    disease_vector_similarity = (DISEASE_GIP_WEIGHT * compute_gip_similarity(training_adjacency.T)
                                 + DISEASE_COSINE_WEIGHT * compute_cosine_similarity(training_adjacency.T))
    lncrna_functional_similarity = fold_arrays_of_fold["training_lncrna_functional_similarity"]
    disease_semantic_similarity = fold_arrays_of_fold["disease_semantic_similarity"]
    lncrna_similarity = np.where(lncrna_functional_similarity != 0, lncrna_functional_similarity,
                                 lncrna_vector_similarity)
    disease_similarity = np.where(disease_semantic_similarity != 0, disease_semantic_similarity,
                                  disease_vector_similarity)
    net2_adjacency = np.block([[lncrna_similarity, training_adjacency], [training_adjacency.T, disease_similarity]])
    net1_adjacency = np.block([
        [np.eye(n_lncrnas), lncrna_mirna_adjacency, np.zeros((n_lncrnas, n_diseases))],
        [lncrna_mirna_adjacency.T, np.eye(n_mirnas), mirna_disease_adjacency],
        [np.zeros((n_diseases, n_lncrnas)), mirna_disease_adjacency.T, np.eye(n_diseases)]])
    return net2_adjacency.copy(), net1_adjacency, net2_adjacency


def normalize_adjacency_with_self_loops(adjacency):
    """D^-1/2 (A + I) D^-1/2 (paper Eq. 8)."""
    adjacency_with_self_loops = adjacency + np.eye(len(adjacency))
    inverse_square_root_degrees = 1.0 / np.sqrt(adjacency_with_self_loops.sum(1))
    return adjacency_with_self_loops * inverse_square_root_degrees[:, None] * inverse_square_root_degrees[None, :]


class GraphConvolutionLayer(torch.nn.Module):
    """X' = ReLU(A_hat X W + B) (paper Eq. 9)."""

    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(input_dim, output_dim))
        self.bias = torch.nn.Parameter(torch.zeros(output_dim))
        torch.nn.init.xavier_uniform_(self.weight)

    def forward(self, node_features, normalized_adjacency):
        return torch.relu(normalized_adjacency @ node_features @ self.weight + self.bias)


class GraphAttentionLayer(torch.nn.Module):
    """e_ij = (W_t h_j)^T tanh(W_t h_i + b); alpha = softmax over the neighbours; h'_i = ReLU(sum_j alpha_ij h_j)
    (paper Eqs. 10-12)."""

    def __init__(self, feature_dim):
        super().__init__()
        self.attention_transform = torch.nn.Linear(feature_dim, feature_dim)
        torch.nn.init.xavier_uniform_(self.attention_transform.weight)
        torch.nn.init.zeros_(self.attention_transform.bias)

    def forward(self, node_features, neighbour_mask):
        transformed_features = node_features @ self.attention_transform.weight.T
        attention_scores = torch.tanh(transformed_features + self.attention_transform.bias) @ transformed_features.T
        attention_scores = attention_scores.masked_fill(~neighbour_mask, float("-inf"))
        return torch.relu(torch.softmax(attention_scores, dim=1) @ node_features)


class ViewEncoder(torch.nn.Module):
    """GCN -> GAT -> GCN of one view (paper Eqs. 13-14)."""

    def __init__(self, input_dim):
        super().__init__()
        self.first_convolution = GraphConvolutionLayer(input_dim, GCN_HIDDEN_DIM)
        self.attention = GraphAttentionLayer(GAT_DIM)
        self.second_convolution = GraphConvolutionLayer(GAT_DIM, VIEW_OUTPUT_DIM)

    def forward(self, node_features, normalized_adjacency, neighbour_mask):
        hidden_features = self.first_convolution(node_features, normalized_adjacency)
        hidden_features = self.attention(hidden_features, neighbour_mask)
        return self.second_convolution(hidden_features, normalized_adjacency)


class MultiViewGraphConvolutionNetwork(torch.nn.Module):
    """Two view encoders and the bilinear decoder (paper Eqs. 15-16); forward returns LD' (n_lncrnas, n_diseases)."""

    def __init__(self, input_dim, n_lncrnas, n_mirnas):
        super().__init__()
        self.n_lncrnas, self.n_mirnas = n_lncrnas, n_mirnas
        self.net1_encoder, self.net2_encoder = ViewEncoder(input_dim), ViewEncoder(input_dim)
        self.lncrna_projection = torch.nn.Parameter(torch.empty(2 * VIEW_OUTPUT_DIM, DECODER_DIM))
        self.disease_projection = torch.nn.Parameter(torch.empty(2 * VIEW_OUTPUT_DIM, DECODER_DIM))
        torch.nn.init.xavier_uniform_(self.lncrna_projection)
        torch.nn.init.xavier_uniform_(self.disease_projection)

    def forward(self, net1_inputs, net2_inputs):
        net1_embeddings = self.net1_encoder(*net1_inputs)
        lncrna_and_disease_rows = torch.cat([net1_embeddings[:self.n_lncrnas],
                                             net1_embeddings[self.n_lncrnas + self.n_mirnas:]])
        node_embeddings = torch.cat([lncrna_and_disease_rows, self.net2_encoder(*net2_inputs)], dim=1)
        lncrna_embeddings, disease_embeddings = node_embeddings[:self.n_lncrnas], node_embeddings[self.n_lncrnas:]
        return torch.sigmoid((lncrna_embeddings @ self.lncrna_projection) @
                             (disease_embeddings @ self.disease_projection).T)


def predict_mvigcn_scores(fold_arrays_of_fold, seed):
    """(scores_by_set, final training loss) of one fold."""
    torch.manual_seed(seed)
    n_lncrnas, n_diseases = fold_arrays_of_fold["n_lncrnas"], fold_arrays_of_fold["n_diseases"]
    n_mirnas = fold_arrays_of_fold["lncrna_mirna_adjacency"].shape[1]
    input_features, net1_adjacency, net2_adjacency = build_mvigcn_views(fold_arrays_of_fold)
    net1_input_features = np.vstack([input_features[:n_lncrnas], np.zeros((n_mirnas, input_features.shape[1])),
                                     input_features[n_lncrnas:]])

    def build_view_inputs(view_features, view_adjacency):
        return (torch.tensor(view_features, dtype=torch.float32),
                torch.tensor(normalize_adjacency_with_self_loops(view_adjacency), dtype=torch.float32),
                torch.tensor((view_adjacency + np.eye(len(view_adjacency))) != 0))
    net1_inputs = build_view_inputs(net1_input_features, net1_adjacency)
    net2_inputs = build_view_inputs(input_features, net2_adjacency)
    training_adjacency = fold_arrays_of_fold["training_lncrna_disease_adjacency"]
    test_cell_mask = fold_arrays.build_test_negative_cell_mask(fold_arrays_of_fold)
    for test_set_name in fold_arrays.TEST_SET_NAMES:
        positive_pairs = fold_arrays_of_fold[f"{test_set_name}_pairs"][fold_arrays_of_fold[f"{test_set_name}_labels"] == 1]
        lncrna_indices, disease_indices = fold_arrays.convert_pairs_to_indices(positive_pairs, n_lncrnas)
        test_cell_mask[lncrna_indices, disease_indices] = True
    positive_cell_mask = training_adjacency > 0
    negative_cell_mask = (training_adjacency == 0) & ~test_cell_mask
    positive_weight = negative_cell_mask.sum() / (positive_cell_mask.sum() + negative_cell_mask.sum())
    targets = torch.tensor(training_adjacency, dtype=torch.float32)
    positive_cells, negative_cells = torch.tensor(positive_cell_mask), torch.tensor(negative_cell_mask)
    model = MultiViewGraphConvolutionNetwork(input_features.shape[1], n_lncrnas, n_mirnas)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    for _ in range(TRAINING_EPOCHS):
        squared_errors = (model(net1_inputs, net2_inputs) - targets) ** 2
        loss = (positive_weight * squared_errors[positive_cells].sum()
                + (1 - positive_weight) * squared_errors[negative_cells].sum()
                + REGULARIZATION_WEIGHT * sum((parameter ** 2).sum() for parameter in model.parameters()))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        association_probabilities = model(net1_inputs, net2_inputs).numpy().astype(np.float64)
    scores_by_set = {}
    for test_set_name in fold_arrays.TEST_SET_NAMES:
        lncrna_indices, disease_indices = fold_arrays.convert_pairs_to_indices(
            fold_arrays_of_fold[f"{test_set_name}_pairs"], n_lncrnas)
        scores_by_set[test_set_name] = association_probabilities[lncrna_indices, disease_indices]
    return scores_by_set, float(loss)


def run_mvigcn(split_names, seed_indices, fold_indices):
    torch.set_num_threads(int(os.environ.get("BASELINE_N_THREADS", "1")))
    for split_name in split_names:
        for seed_index in seed_indices:
            for fold_index in fold_indices:
                if fold_arrays.is_fold_done(METHOD_NAME, split_name, seed_index, fold_index):
                    continue
                start_time = time.time()
                fold_arrays_of_fold = fold_arrays.load_fold_arrays(split_name, fold_index)
                scores_by_set, final_loss = predict_mvigcn_scores(fold_arrays_of_fold,
                                                                  BASE_SEED + fold_index + 1000 * seed_index)
                fold_arrays.save_fold_scores(METHOD_NAME, split_name, seed_index, fold_index, scores_by_set,
                                             fold_arrays_of_fold,
                                             {"protocol": "paper (our implementation)", "epochs": TRAINING_EPOCHS,
                                              "final_training_loss": final_loss,
                                              "seconds": round(time.time() - start_time, 1)})


if __name__ == "__main__":
    run_mvigcn(*parse_run_arguments())
