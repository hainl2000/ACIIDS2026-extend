"""Original LDAGM through the old repo's experiments/run_ldagm_original.py, with the test scores saved
(old_repo_baselines.py), without editing the old repo. A paper split must be linked into ../ACIIDS2026/our_dataset/
(symlink to data/paper_datasets/<split>).

  python published_baselines/run_old_repo_ldagm_original.py build <split>     (project env) A/ and A_encoder/ inputs:
      paper split: sandbox copy with basic/ in the notebook's format (one id per line: DOID, or
      unmapped:<disease index> for a disease without one), then the old build_ldagm_original_inputs.py steps
      (prep in the base env, GCN-AE); a split of the old repo: build_ldagm_original_inputs.build as it is. A split
      whose inputs are in the old repo's archive (dataset1_v2026_leaf) needs no build: run_fold reads them there.
  python published_baselines/run_old_repo_ldagm_original.py run <split> <seed> [fold index]   (project env)
      run_fold of each fold whose scores are not saved yet (or of the fold given)
      -> ../ACIIDS2026/logs/ldagm_original/<split>_noval_s<seed>_f<fold>.json   AUC / AUPR, as the old runner writes them
         cache/published_baselines/ldagm_original/ldagm_original_<split>_seed<k>_fold<k>.{npz,json}

Hyper-parameters: run_fold takes upstream main.py's block of the benchmark the split's name starts with (dataset1 = Fu,
dataset2 = Zhou). A paper split gets the "dataset2" block: its annotations are direct, as Zhou's.
Scores: run_fold scores the test sets in the order U, D, H, MIX on data.fold_sets' pairs (positives, then negatives) and
calls roc_auc_score twice per set, first on the model's scores, then on the degree rule. The hook wraps the runner's
roc_auc_score and records its arguments; the model's scores are the first call of each pair.
"""
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

import fold_arrays
import old_repo_baselines
from old_repo_baselines import OLD_REPO_DIR

os.chdir(OLD_REPO_DIR)
sys.path.insert(0, OLD_REPO_DIR)
sys.path.insert(0, f"{OLD_REPO_DIR}/experiments")

METHOD_NAME = "ldagm_original"
AUC_CALLS_PER_TEST_SET = 2   # the model's scores, then the degree rule


def build_paper_split_inputs(build_module, split_name):
    """Sandbox copy of a paper split with basic/ in the notebook's format, then its A/ and A_encoder/."""
    source_dir = f"{OLD_REPO_DIR}/our_dataset/{split_name}"
    sandbox_dir = f"{build_module.SANDBOX}/our_dataset/{split_name}"
    shutil.rmtree(sandbox_dir, ignore_errors=True)
    shutil.copytree(source_dir, sandbox_dir, ignore=shutil.ignore_patterns("provenance"))
    disease_table = pd.read_csv(f"{source_dir}/basic/disease.csv")
    disease_ids = [doid if isinstance(doid, str) else f"unmapped:{disease_index}"
                   for disease_index, doid in enumerate(disease_table["doid"])]
    for file_name, names in (("disease.csv", disease_ids),
                             ("lncRNA.csv", list(pd.read_csv(f"{source_dir}/basic/lncRNA.csv")["name"])),
                             ("miRNA.csv", list(pd.read_csv(f"{source_dir}/basic/miRNA.csv", dtype=str)["name"]))):
        with open(f"{sandbox_dir}/basic/{file_name}", "w") as basic_file:
            basic_file.write("".join(f"{name}\n" for name in names))
    for folder_name in ("A", "A_encoder"):
        os.makedirs(f"{sandbox_dir}/{folder_name}", exist_ok=True)
    subprocess.run([build_module.BASE_PY, f"{OLD_REPO_DIR}/experiments/build_ldagm_original_inputs.py", "prep",
                    split_name], check=True)
    n_folds = len(np.load(f"{source_dir}/index/positive5foldsidx.npy", allow_pickle=True))
    os.chdir(build_module.SANDBOX)
    build_module.gcn_ae(split_name, n_folds)
    os.chdir(OLD_REPO_DIR)
    for file_name in ("index/positive5foldsidx.npy", "index/negative5foldsidx.npy", "interaction/lnc_di.csv"):
        with open(f"{source_dir}/{file_name}", "rb") as source_file, open(f"{sandbox_dir}/{file_name}", "rb") as copy_file:
            assert source_file.read() == copy_file.read(), file_name
    print(f"{split_name}: A/ and A_encoder/ built in {sandbox_dir}", flush=True)


def install_score_recorder(run_module, auc_calls):
    """Wrap the runner's roc_auc_score so that each call appends (labels, scores) to auc_calls."""
    original_roc_auc_score = run_module.roc_auc_score

    def recording_roc_auc_score(labels, scores, *auc_arguments, **auc_keyword_arguments):
        auc_calls.append((np.asarray(labels, dtype=np.float64).copy(), np.asarray(scores, dtype=np.float64).copy()))
        return original_roc_auc_score(labels, scores, *auc_arguments, **auc_keyword_arguments)
    run_module.roc_auc_score = recording_roc_auc_score


def run_ldagm_fold_with_scores(run_module, split_name, seed_index, fold_index, degree_matched_negative_pairs,
                               auc_calls):
    """run_ldagm_original.run_fold of one fold, then its scores saved (auc_calls: the list install_score_recorder
    fills)."""
    result_path = f"{run_module.LOGS}/{split_name}_noval_s{seed_index}_f{fold_index}.json"
    old_repo_baselines.back_up_old_repo_result(result_path)
    auc_calls.clear()
    run_module.run_fold(split_name, fold_index, seed_index, degree_matched_negative_pairs)
    fold_record = old_repo_baselines.load_old_repo_result(result_path)["fold"]
    fold_inputs = fold_arrays.load_fold_arrays(split_name, fold_index)
    pairs_by_label = run_module.data.fold_sets(split_name, fold_index, degree_matched_negative_pairs)
    assert len(auc_calls) == AUC_CALLS_PER_TEST_SET * len(fold_arrays.TEST_SET_NAMES)
    scores_by_set = {}
    for set_position, test_set_name in enumerate(fold_arrays.TEST_SET_NAMES):
        positive_pairs, negative_pairs = pairs_by_label[fold_arrays.PAPER_LABEL_BY_TEST_SET[test_set_name]]
        old_repo_baselines.check_pairs_match_fold_inputs(fold_inputs, test_set_name, positive_pairs, negative_pairs)
        labels, scores = auc_calls[AUC_CALLS_PER_TEST_SET * set_position]
        assert np.array_equal(labels, fold_inputs[f"{test_set_name}_labels"])
        scores_by_set[test_set_name] = scores
    old_repo_baselines.save_old_repo_fold_scores(
        METHOD_NAME, split_name, seed_index, fold_index, scores_by_set, fold_record,
        {"protocol": "noval", "epochs": fold_record["chosen_epoch"], "seconds": fold_record["seconds"],
         "old_repo_result": os.path.relpath(result_path, OLD_REPO_DIR)})


if __name__ == "__main__":
    step, split_name = sys.argv[1], sys.argv[2]
    if step == "build":
        build_module = old_repo_baselines.load_old_repo_script("build_ldagm_original_inputs")
        old_repo_baselines.override_runner_setting(build_module, "BASE_PY", "ACIIDS_LDAGM_PREP_PYTHON")
        if old_repo_baselines.is_paper_dataset_split(split_name):
            build_paper_split_inputs(build_module, split_name)
        else:
            build_module.build(split_name)
    else:
        seed_index = int(sys.argv[3])
        old_repo_baselines.install_test_negative_scheme()
        run_module = old_repo_baselines.load_old_repo_script("run_ldagm_original")
        old_repo_baselines.redirect_old_runner_outputs(run_module, METHOD_NAME, ["LOGS"])
        if old_repo_baselines.is_paper_dataset_split(split_name):
            run_module.HP_BY_BENCHMARK[split_name.split("_")[0]] = run_module.HP_BY_BENCHMARK["dataset2"]
        auc_calls = []
        install_score_recorder(run_module, auc_calls)
        degree_matched_negative_pairs = run_module.data.degree_matched_negatives(split_name)
        fold_indices = [int(sys.argv[4])] if len(sys.argv) > 4 else range(fold_arrays.N_FOLDS)
        for fold_index in fold_indices:
            if not fold_arrays.is_fold_done(METHOD_NAME, split_name, seed_index, fold_index):
                run_ldagm_fold_with_scores(run_module, split_name, seed_index, fold_index,
                                           degree_matched_negative_pairs, auc_calls)
        print(f"{split_name} seed {seed_index}: done", flush=True)
