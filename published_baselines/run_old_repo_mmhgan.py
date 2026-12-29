"""MMHGAN through the old repo's runner (../ACIIDS2026/experiments/run_mmhgan.py), with the test scores saved
(old_repo_baselines.py), without editing the old repo. A paper split must be linked into ../ACIIDS2026/our_dataset/
(symlink to data/paper_datasets/<split>).

    /opt/homebrew/anaconda3/bin/python published_baselines/run_old_repo_mmhgan.py <split> <paper|val> <seed> [fold index]
      -> ../ACIIDS2026/logs/mmhgan/<split>_<protocol>_s<seed>_f<fold>.json      AUC / AUPR, as the old runner writes them
         cache/published_baselines/mmhgan[_validation]/mmhgan[...]_<split>_seed<k>_fold<k>.{npz,json}
      Without a fold index, each fold whose scores are not saved yet runs in its own process.

One change on top of the old runner's (its docstring lists changes 1-7), applied to the copy of their train.py that
run_mmhgan.code_dir writes for the split:
  8. train.py adds case-study edges from the hard-coded disease node 251 (a disease of Fu's dataset) to every lncRNA.
     They carry no training flag (never trained on) and their scores are never read, but on a dataset with at most 251
     diseases node 251 does not exist: DGL then adds nodes 239.. 251 as lncRNA-typed nodes, and the metapath layers
     index past the graph (IndexError). The case disease is set to the last disease (ND - 1) there; on Fu, Zhou and
     every dataset with more than 251 diseases the code is unchanged.

Scores: run() records the output of every eval-mode HGANMDA.forward (one evaluation per epoch, then Train's final ones)
and reads the disease -> lncRNA direction. The hook wraps HGANMDA.forward the same way, underneath run()'s own wrapper,
and the scores of the epoch run() keeps (chosen_epoch of its json; paper: the last) are saved.
"""
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fold_arrays
import old_repo_baselines
from old_repo_baselines import OLD_REPO_DIR

os.chdir(OLD_REPO_DIR)
sys.path.insert(0, OLD_REPO_DIR)
sys.path.insert(0, f"{OLD_REPO_DIR}/experiments")

CASE_STUDY_DISEASE_LINE = "        case_disease.append(251)\n"
SCORE_METHOD_NAME_BY_PROTOCOL = {"paper": "mmhgan", "val": "mmhgan_validation"}


def prepare_mmhgan_code(mmhgan_runner, split_name):
    """run_mmhgan.code_dir of the split, plus change 8 when the split has at most 251 diseases; returns the folder.
    Under old_repo_baselines.hold_code_preparation_lock: the folds start as parallel processes."""
    with old_repo_baselines.hold_code_preparation_lock():
        return _write_mmhgan_code(mmhgan_runner, split_name)


def _write_mmhgan_code(mmhgan_runner, split_name):
    """prepare_mmhgan_code without the lock."""
    code_dir = mmhgan_runner.code_dir(split_name)
    n_diseases = mmhgan_runner.sizes(split_name)[1]
    train_script_path = f"{code_dir}/train.py"
    with open(train_script_path, encoding="utf-8") as train_script_file:
        train_script = train_script_file.read()
    if n_diseases <= 251 and CASE_STUDY_DISEASE_LINE in train_script:
        assert train_script.count(CASE_STUDY_DISEASE_LINE) == 1
        with open(train_script_path, "w", encoding="utf-8") as train_script_file:
            train_script_file.write(train_script.replace(CASE_STUDY_DISEASE_LINE,
                                                         f"        case_disease.append({n_diseases - 1})\n"))
        case_disease_diff = subprocess.run(["diff", "-u", f"{mmhgan_runner.ROOT}/cache/mmhgan_cells/train.py",
                                            train_script_path], capture_output=True, text=True).stdout
        os.makedirs(mmhgan_runner.LOGS, exist_ok=True)
        with open(f"{mmhgan_runner.LOGS}/case_disease_{split_name}.diff", "w") as diff_file:
            diff_file.write(case_disease_diff.replace(mmhgan_runner.ROOT + "/", ""))
    return code_dir


def install_score_recorder(mmhgan_runner, split_name, score_records):
    """Wrap run_mmhgan.load_code so that every eval-mode HGANMDA.forward appends {(lncRNA node id, disease node id):
    score} of the disease -> lncRNA direction to score_records, as run() reads its scores. In MMHGAN's graph a disease's
    node id is its index and a lncRNA's is n_diseases + its index; the keys use this repository's node ids."""
    original_load_code = mmhgan_runner.load_code
    n_lncrnas, n_diseases, _ = mmhgan_runner.sizes(split_name)

    def load_code_with_score_recorder(code):
        train = original_load_code(code)
        hganmda_class = sys.modules["model1"].HGANMDA
        original_forward = hganmda_class.forward

        def recording_forward(self, *forward_arguments):
            output = original_forward(self, *forward_arguments)
            if not self.training:
                source_node_tensor, target_node_tensor = forward_arguments[-2:]   # their forward(G, G0, GL, GD,
                source_node_ids, target_node_ids = source_node_tensor.numpy(), target_node_tensor.numpy()  # diseases, lncrnas)
                scores = output.detach().numpy().ravel()
                is_disease_to_lncrna = source_node_ids < n_diseases
                score_records.append({
                    (int(lncrna_node_id) - n_diseases, n_lncrnas + int(disease_node_id)): float(score)
                    for disease_node_id, lncrna_node_id, score in zip(source_node_ids[is_disease_to_lncrna],
                                                                      target_node_ids[is_disease_to_lncrna],
                                                                      scores[is_disease_to_lncrna])})
            return output
        hganmda_class.forward = recording_forward
        return train
    mmhgan_runner.load_code = load_code_with_score_recorder


def run_mmhgan_fold_with_scores(mmhgan_runner, split_name, protocol, seed_index, fold_index):
    """run_mmhgan.run of one fold, then its scores saved."""
    result_path = f"{mmhgan_runner.LOGS}/{split_name}_{protocol}_s{seed_index}_f{fold_index}.json"
    old_repo_baselines.back_up_old_repo_result(result_path)
    score_records = []
    install_score_recorder(mmhgan_runner, split_name, score_records)
    mmhgan_runner.run(split_name, protocol, seed_index, fold_index)
    fold_record = old_repo_baselines.load_old_repo_result(result_path)["fold"]
    assert fold_record["fold"] == fold_index + 1 and len(score_records) >= fold_record["epochs_run"]
    old_repo_baselines.save_old_repo_fold_scores(
        SCORE_METHOD_NAME_BY_PROTOCOL[protocol], split_name, seed_index, fold_index,
        old_repo_baselines.look_up_pair_scores(fold_arrays.load_fold_arrays(split_name, fold_index),
                                               score_records[fold_record["chosen_epoch"] - 1]),
        fold_record,
        {"protocol": protocol, "chosen_epoch": fold_record["chosen_epoch"], "epochs_run": fold_record["epochs_run"],
         "seconds": fold_record["seconds"], "old_repo_result": os.path.relpath(result_path, OLD_REPO_DIR)})


if __name__ == "__main__":
    split_name, protocol, seed_index = sys.argv[1], sys.argv[2], int(sys.argv[3])
    mmhgan_runner = old_repo_baselines.load_old_repo_script("run_mmhgan")
    old_repo_baselines.install_test_negative_scheme()
    old_repo_baselines.redirect_old_runner_outputs(mmhgan_runner, SCORE_METHOD_NAME_BY_PROTOCOL[protocol],
                                                   ["LOGS", "RUNS"])
    prepare_mmhgan_code(mmhgan_runner, split_name)
    if len(sys.argv) > 4:                              # one fold (run() wraps their functions: one fold per process)
        if not fold_arrays.is_fold_done(SCORE_METHOD_NAME_BY_PROTOCOL[protocol], split_name, seed_index,
                                        int(sys.argv[4])):
            run_mmhgan_fold_with_scores(mmhgan_runner, split_name, protocol, seed_index, int(sys.argv[4]))
    else:
        for fold_index in range(fold_arrays.N_FOLDS):
            if not fold_arrays.is_fold_done(SCORE_METHOD_NAME_BY_PROTOCOL[protocol], split_name, seed_index,
                                            fold_index):
                subprocess.run([sys.executable, os.path.abspath(__file__), split_name, protocol, str(seed_index),
                                str(fold_index)], check=True)
