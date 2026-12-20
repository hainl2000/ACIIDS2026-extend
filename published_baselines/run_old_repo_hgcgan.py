"""HGC-GAN through the old repo's runner (../ACIIDS2026/experiments/run_hgcgan.py; its docstring lists the changes made
to run the original code), with the test scores saved (old_repo_baselines.py), without editing the old repo.

    /opt/homebrew/anaconda3/bin/python published_baselines/run_old_repo_hgcgan.py <split> <val|paper> <seed>
      -> ../ACIIDS2026/logs/hgcgan/<split>_<protocol>_s<seed>.json        AUC / AUPR, as the old runner writes them
         cache/published_baselines/hgcgan_<validation|paper>/hgcgan_<...>_<split>_seed<k>_fold<k>.{npz,json}

Base conda env (DGL 2.2), as the old runner. A paper split must be linked into ../ACIIDS2026/our_dataset/.
run_hgcgan.run trains the 5 folds in one call. In every epoch train.main scores each evaluation cell once, in the order of
the cells it is given, and passes the scores to roc_auc_score, which run() replaces with its selection_auc. The hook
wraps train.main and records those scores, one list per epoch. run() keeps the epoch with the best selection AUC (paper:
test U, as the original code; val: validation) and writes its number as chosen_epoch; the scores of that epoch are saved.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fold_arrays
import old_repo_baselines

SCORE_METHOD_NAME_BY_PROTOCOL = {"val": "hgcgan_validation", "paper": "hgcgan_paper"}
EVALUATION_CELLS_ARGUMENT_POSITION = 9   # run(): train.main(n_l, n_d, epochs, 50, 50, 0.1, 32, input_net,
                                         # true_input_net, [[lncRNA index ...], [disease index ...]], ...)


def install_score_recorder(hgcgan_runner, epoch_scores_by_fold):
    """Wrap run_hgcgan.setup so that train.main appends, for each fold, (evaluation cells, [scores of each epoch]) to
    epoch_scores_by_fold. A cell is (lncRNA index, disease index)."""
    original_setup = hgcgan_runner.setup

    def setup_with_score_recorder():
        torch, dgl, train, model_module, get_hetero_graph = original_setup()
        original_main = train.main

        def main_with_score_recorder(*main_arguments):
            evaluation_cells = list(zip(*main_arguments[EVALUATION_CELLS_ARGUMENT_POSITION]))
            scores_by_epoch = []
            selection_auc = train.roc_auc_score

            def recording_selection_auc(labels, scores):
                scores_by_epoch.append([float(score) for score in scores])
                return selection_auc(labels, scores)
            train.roc_auc_score = recording_selection_auc
            try:
                return original_main(*main_arguments)
            finally:
                train.roc_auc_score = selection_auc
                epoch_scores_by_fold.append((evaluation_cells, scores_by_epoch))
        train.main = main_with_score_recorder
        return torch, dgl, train, model_module, get_hetero_graph
    hgcgan_runner.setup = setup_with_score_recorder


def run_hgcgan_with_scores(split_name, protocol, seed_index):
    method_name = SCORE_METHOD_NAME_BY_PROTOCOL[protocol]
    if all(fold_arrays.is_fold_done(method_name, split_name, seed_index, fold_index)
           for fold_index in range(fold_arrays.N_FOLDS)):
        print(f"{method_name} {split_name} seed{seed_index}: scores already saved", flush=True)
        return
    os.chdir(old_repo_baselines.OLD_REPO_DIR)
    hgcgan_runner = old_repo_baselines.load_old_repo_script("run_hgcgan")
    old_repo_baselines.install_test_negative_scheme()
    old_repo_baselines.redirect_old_runner_outputs(hgcgan_runner, method_name, ["LOGS"])
    result_path = os.path.abspath(f"{hgcgan_runner.LOGS}/{split_name}_{protocol}_s{seed_index}.json")
    old_repo_baselines.back_up_old_repo_result(result_path)
    epoch_scores_by_fold = []
    install_score_recorder(hgcgan_runner, epoch_scores_by_fold)
    hgcgan_runner.run(split_name, protocol, seed_index)
    hgcgan_result = old_repo_baselines.load_old_repo_result(result_path)
    assert len(hgcgan_result["folds"]) == len(epoch_scores_by_fold) == fold_arrays.N_FOLDS
    for fold_index, (fold_record, (evaluation_cells, scores_by_epoch)) in enumerate(
            zip(hgcgan_result["folds"], epoch_scores_by_fold)):
        assert fold_record["fold"] == fold_index + 1 and len(scores_by_epoch) == fold_record["epochs_run"]
        n_lncrnas = fold_arrays.load_fold_arrays(split_name, fold_index)["n_lncrnas"]
        chosen_epoch_scores = scores_by_epoch[fold_record["chosen_epoch"] - 1]
        score_by_pair = {(lncrna_index, n_lncrnas + disease_index): score
                         for (lncrna_index, disease_index), score in zip(evaluation_cells, chosen_epoch_scores)}
        old_repo_baselines.save_old_repo_fold_scores(
            method_name, split_name, seed_index, fold_index,
            old_repo_baselines.look_up_pair_scores(fold_arrays.load_fold_arrays(split_name, fold_index), score_by_pair),
            fold_record,
            {"protocol": protocol, "chosen_epoch": fold_record["chosen_epoch"], "epochs_run": fold_record["epochs_run"],
             "seconds": fold_record["seconds"],
             "old_repo_result": os.path.relpath(result_path, old_repo_baselines.OLD_REPO_DIR)})


if __name__ == "__main__":
    run_hgcgan_with_scores(sys.argv[1], sys.argv[2], int(sys.argv[3]))
