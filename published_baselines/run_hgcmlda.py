"""HGCMLDA (github.com/aI-area/HGCMLDA at d7acb68) on our leaf splits, with the authors' model and training step.

    /opt/homebrew/anaconda3/envs/conda_hgcmlda/bin/python published_baselines/run_hgcmlda.py [split ...]
        [--seeds 0,1,2] [--folds 1,2]
      -> cache/published_baselines/hgcmlda/hgcmlda_<split>_seed<k>_fold<k>.{npz,json}

Environment conda_hgcmlda: the versions of the authors' README (python 3.8, torch 1.13.1, numpy 1.24).

Code: data_and_code_for_Dataset1/ of the pinned commit, copied verbatim (published_code.extract_published_code), and
data_and_code_for_Dataset2/ for hgcmlda_dataset2_leaf, the leaf split of the authors' own Dataset2 (CODE_FOLDER_BY_SPLIT;
the folder differs from Dataset1's in its settings and in two unused Conv1d layers of Module.py left out, which changes
the order of the random initialisation). One process imports one folder: a run takes splits of one folder only.
Module.py (HGCMLDA model), ConstructHW.py + hypergraph_construct_{KNN,GMM}.py (hypergraphs), utils.py (Myloss,
kl_loss), prepareData.py (Gauss_L, Gauss_D) are imported unchanged. main_experiments.train_epoch / test are
reproduced here line by line, with three changes made from outside:
  1. inputs: their prepare_data reads LDA.txt / LFS.txt / DSS.txt and splits the pairs itself; here the fold's training
     matrix (test positives removed) is train_adj; IL = LFS where LFS != 0 else Gauss_L, ID = DSS where DSS != 0 else
     Gauss_D (their integration loops), with LFS = Chen et al. 2015 functional similarity of the TRAINING graph,
     DSS = Disease-Ontology semantic similarity, and Gauss_L / Gauss_D computed on the TRAINING matrix (their
     prepare_data computes them on ld_true, the full matrix with the test links: a test leak).
     one_index = training positives; zero_index = every other unknown cell except the fold's test pairs (their
     protocol: all zeros outside the test fold).
  2. kl_loss(253, 861) (Dataset2: kl_loss(310, 2853)) is hard-coded to the dataset's sizes: here
     kl_loss(n_diseases, n_lncrnas).
  3. Module.sample_latent calls .cuda(0): on the CPU (ACIIDS_BASELINE_DEVICE unset or cpu, whether a GPU exists or
     not), Tensor.cuda returns the tensor unchanged; with ACIIDS_BASELINE_DEVICE=cuda the model and every input go
     to that device, as their main_experiments.py does (.cuda(0) then expects it to be cuda:0).
Settings of each folder (param.py / main_experiments.py, HGCMLDA_PARAMS_BY_CODE_FOLDER): Dataset1 1550 epochs, beta
0.05, K_neigs [11]; Dataset2 1600 epochs, beta 0.04, K_neigs [14]; both Adam learning rate 1e-4, hidden_list [128, 128],
num_proj_hidden 64, GMM clusters [9]. Protocol "paper": the last epoch, nothing selected.
Seeds: Module.seed_torch(1234 + fold + 1000 * seed) before the model is built (1234 = their seed).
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
import published_code
from fold_arrays import parse_run_arguments

METHOD_NAME = "hgcmlda"
HGCMLDA_SEED = 1234
LEARNING_RATE = 1e-4
HIDDEN_DIMS = [128, 128]
PROJECTION_HIDDEN_DIM = 64
GMM_CLUSTER_COUNTS = [9]
DEFAULT_CODE_FOLDER = "data_and_code_for_Dataset1"
CODE_FOLDER_BY_SPLIT = {"hgcmlda_dataset2_leaf": "data_and_code_for_Dataset2",   # the authors' own Dataset2,
                        "hgcmlda_dataset2_v2026_leaf": "data_and_code_for_Dataset2",   # its update,
                        "hgcmlda_dataset2_completed_leaf": "data_and_code_for_Dataset2"}   # and its completed labels
HGCMLDA_PARAMS_BY_CODE_FOLDER = {   # param.py (epoch, beta) and main_experiments.py (K_neigs) of each folder
    "data_and_code_for_Dataset1": {"training_epochs": 1550, "beta": 0.05, "knn_neighbour_counts": [11]},
    "data_and_code_for_Dataset2": {"training_epochs": 1600, "beta": 0.04, "knn_neighbour_counts": [14]}}


def return_tensor_unchanged(tensor, *_, **__):
    """Stand-in for Tensor.cuda when HGCMLDA runs on the CPU (Module.sample_latent calls .cuda(0))."""
    return tensor


def choose_code_folder(split_names):
    """The authors' code folder of the splits (CODE_FOLDER_BY_SPLIT, else Dataset1's); they must share one."""
    code_folders = {CODE_FOLDER_BY_SPLIT.get(split_name, DEFAULT_CODE_FOLDER) for split_name in split_names}
    assert len(code_folders) == 1, f"run the splits of each code folder in their own process: {code_folders}"
    return code_folders.pop()


def import_hgcmlda_modules(code_folder):
    """(Module, ConstructHW, utils, prepareData) of the verbatim copy of code_folder; utils parses sys.argv at import,
    so it sees an empty command line (their defaults)."""
    code_dir = f"{published_code.extract_published_code(METHOD_NAME)}/{code_folder}"
    sys.path.insert(0, code_dir)
    command_line = sys.argv
    sys.argv = [command_line[0]]
    try:
        import ConstructHW
        import Module
        import prepareData
        import utils
    finally:
        sys.argv = command_line
    hgcmlda_params = HGCMLDA_PARAMS_BY_CODE_FOLDER[code_folder]
    assert utils.args.beta == hgcmlda_params["beta"] and utils.args.epoch == hgcmlda_params["training_epochs"]
    return Module, ConstructHW, utils, prepareData


def predict_hgcmlda_scores(fold_arrays_of_fold, seed, hgcmlda_modules, hgcmlda_params, device=None):
    """(scores_by_set, final training loss) of one fold; hgcmlda_params: HGCMLDA_PARAMS_BY_CODE_FOLDER entry; device:
    the torch.device of the model and its inputs (default the CPU), as their main_experiments.py moves them."""
    device = device if device is not None else torch.device("cpu")
    Module, ConstructHW, utils, prepareData = hgcmlda_modules
    n_lncrnas, n_diseases = fold_arrays_of_fold["n_lncrnas"], fold_arrays_of_fold["n_diseases"]
    training_adjacency = fold_arrays_of_fold["training_lncrna_disease_adjacency"]
    lncrna_functional_similarity = fold_arrays_of_fold["training_lncrna_functional_similarity"]
    disease_semantic_similarity = fold_arrays_of_fold["disease_semantic_similarity"]
    disease_gip_similarity = prepareData.Gauss_D(training_adjacency, n_diseases)
    lncrna_gip_similarity = prepareData.Gauss_L(training_adjacency, n_lncrnas)
    integrated_disease_similarity = np.where(disease_semantic_similarity == 0, disease_gip_similarity,
                                             disease_semantic_similarity)
    integrated_lncrna_similarity = np.where(lncrna_functional_similarity == 0, lncrna_gip_similarity,
                                            lncrna_functional_similarity)
    test_cell_mask = fold_arrays.build_test_negative_cell_mask(fold_arrays_of_fold)
    for test_set_name in fold_arrays.TEST_SET_NAMES:
        positive_pairs = fold_arrays_of_fold[f"{test_set_name}_pairs"][fold_arrays_of_fold[f"{test_set_name}_labels"] == 1]
        lncrna_indices, disease_indices = fold_arrays.convert_pairs_to_indices(positive_pairs, n_lncrnas)
        test_cell_mask[lncrna_indices, disease_indices] = True
    one_index = [list(axis_indices) for axis_indices in np.nonzero(training_adjacency > 0)]
    zero_index = [list(axis_indices) for axis_indices in np.nonzero((training_adjacency == 0) & ~test_cell_mask)]
    train_adj = torch.FloatTensor(training_adjacency).to(device)

    # ---- main_experiments.main / train_epoch, with our inputs
    Module.seed_torch(seed)
    model = Module.HGCMLDA(n_lncrnas, n_diseases, HIDDEN_DIMS, PROJECTION_HIDDEN_DIM, utils.args).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    model.train()
    regression_crit = utils.Myloss()
    concat_lnc_tensor = torch.FloatTensor(integrated_lncrna_similarity)
    concat_dis_tensor = torch.FloatTensor(integrated_disease_similarity)
    G_lnc_Kn = ConstructHW.constructHW_knn(concat_lnc_tensor.numpy(), K_neigs=hgcmlda_params["knn_neighbour_counts"],
                                           is_probH=False)
    G_lnc_Gm = ConstructHW.constructHW_gmm(concat_lnc_tensor.numpy(), clusters=GMM_CLUSTER_COUNTS)
    G_dis_Kn = ConstructHW.constructHW_knn(concat_dis_tensor.numpy(), K_neigs=hgcmlda_params["knn_neighbour_counts"],
                                           is_probH=False)
    G_dis_Gm = ConstructHW.constructHW_gmm(concat_dis_tensor.numpy(), clusters=GMM_CLUSTER_COUNTS)
    concat_lnc_tensor, concat_dis_tensor = concat_lnc_tensor.to(device), concat_dis_tensor.to(device)
    G_lnc_Kn, G_lnc_Gm, G_dis_Kn, G_dis_Gm = (hypergraph.to(device) for hypergraph in (G_lnc_Kn, G_lnc_Gm, G_dis_Kn,
                                                                                       G_dis_Gm))
    loss_kl = utils.kl_loss(n_diseases, n_lncrnas)
    for _ in range(hgcmlda_params["training_epochs"]):
        score, lnc_cl_loss, dis_cl_loss, reconstruction_VAE = model(concat_lnc_tensor, concat_dis_tensor, G_lnc_Kn,
                                                                    G_lnc_Gm, G_dis_Kn, G_dis_Gm, train_adj, train_adj.T)
        loss_k = loss_kl(model.z_disease_log_std, model.z_disease_mean, model.z_lncRNA_log_std, model.z_lncRNA_mean)
        reconstruction_VAE = reconstruction_VAE.float()
        loss_v = loss_k + regression_crit(one_index, zero_index, train_adj, reconstruction_VAE)
        recover_loss = regression_crit(one_index, zero_index, train_adj, score)
        tol_loss = recover_loss + 0.1 * (lnc_cl_loss + dis_cl_loss) + 0.15 * loss_v
        optimizer.zero_grad()
        tol_loss.backward()
        optimizer.step()
    # ---- main_experiments.test
    model.eval()
    with torch.no_grad():
        score, _, _, _ = model(concat_lnc_tensor, concat_dis_tensor, G_lnc_Kn, G_lnc_Gm, G_dis_Kn, G_dis_Gm,
                               train_adj, train_adj.T)
    association_scores = score.cpu().numpy().astype(np.float64)
    scores_by_set = {}
    for test_set_name in fold_arrays.TEST_SET_NAMES:
        lncrna_indices, disease_indices = fold_arrays.convert_pairs_to_indices(
            fold_arrays_of_fold[f"{test_set_name}_pairs"], n_lncrnas)
        scores_by_set[test_set_name] = association_scores[lncrna_indices, disease_indices]
    return scores_by_set, float(tol_loss)


def run_hgcmlda(split_names, seed_indices, fold_indices):
    torch.set_num_threads(int(os.environ.get("BASELINE_N_THREADS", "1")))
    device = torch.device(os.environ.get("ACIIDS_BASELINE_DEVICE", "cpu"))
    if device.type != "cuda":
        torch.Tensor.cuda = return_tensor_unchanged
    code_folder = choose_code_folder(split_names)
    hgcmlda_params = HGCMLDA_PARAMS_BY_CODE_FOLDER[code_folder]
    hgcmlda_modules = import_hgcmlda_modules(code_folder)
    for split_name in split_names:
        for seed_index in seed_indices:
            for fold_index in fold_indices:
                if fold_arrays.is_fold_done(METHOD_NAME, split_name, seed_index, fold_index):
                    continue
                start_time = time.time()
                fold_arrays_of_fold = fold_arrays.load_fold_arrays(split_name, fold_index)
                scores_by_set, final_loss = predict_hgcmlda_scores(
                    fold_arrays_of_fold, HGCMLDA_SEED + fold_index + 1000 * seed_index, hgcmlda_modules,
                    hgcmlda_params, device)
                fold_arrays.save_fold_scores(METHOD_NAME, split_name, seed_index, fold_index, scores_by_set,
                                             fold_arrays_of_fold,
                                             {"protocol": "paper", "epochs": hgcmlda_params["training_epochs"],
                                              "code_folder": code_folder, "device": str(device),
                                              "final_training_loss": final_loss,
                                              "seconds": round(time.time() - start_time, 1)})


if __name__ == "__main__":
    run_hgcmlda(*parse_run_arguments())
