"""Test predictions of every method of the test-negative schemes, one row per scored pair, gathered into one small file
per scheme (project environment). Download these files instead of the scheme folders: a scheme's fold inputs also hold
the graph matrices, about 1 GB per scheme.

    python negative_ratio_ablation/export_pair_predictions.py [<scheme name> ...] [--output-dir <dir>]
      -> <output dir>/<scheme>_pair_predictions.csv.gz   one row per (split, seed, fold, test set, pair): scheme, split,
             seed, fold, test_set, paper_label, lncrna_index, disease_index, lncrna_name, disease_name, label, then one
             <method>_score column per method, empty where the method has no saved fold for that split, seed and fold
         <output dir>/<scheme>_saved_folds.csv          one row per (split, method, seed): the folds saved

With no scheme name, every scheme under cache/negative_ratio_ablation that has a results folder. The default output
folder is cache/pair_predictions.

A method is a results/<method> folder holding saved folds: <method>_<split>_seed<k>_fold<k>.json and .npz, written
together by published_baselines/fold_arrays.save_fold_scores (so the vghb_features and *_runs folders are not methods).
The scores of a saved fold are in the row order of the test pairs of the scheme's fold_inputs/<split>_fold<k>.npz; the
labels saved with them are checked against these pairs' labels, and a fold whose labels differ (scores of an older
build of the test negatives) is left out with a warning. Each method keeps its own score scale: our model's scores are
logits, the baselines' are what their drivers return. Within a split and fold, every seed that any method saved gets
its own rows, so a method with fewer seeds has empty cells in the rows of the other seeds.

lncrna_index and disease_index are the row and column of the pair in the split's lncRNA-disease matrix
(disease_index = disease node id - n_lncrnas); lncrna_name and disease_name are that matrix's row and column names in
<dataset dir>/<split>/interaction/lnc_di.csv (disease names are DOIDs in our splits, the published names in the
published datasets).
"""
import argparse
import glob
import os
import re
import sys

ABLATION_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ABLATION_DIR)
import method_registry  # noqa: E402
import scheme_layout  # noqa: E402
import summarize_ablation  # noqa: E402

TEST_SET_NAMES = summarize_ablation.TEST_SET_NAMES
PAPER_LABEL_BY_TEST_SET = summarize_ablation.PAPER_LABEL_BY_TEST_SET
DEFAULT_OUTPUT_DIR = os.path.join(scheme_layout.REPOSITORY_ROOT, "cache", "pair_predictions")
FOLD_INPUT_FILE_PATTERN = re.compile(r"(?P<split_name>.+)_fold(?P<fold_number>\d+)\.npz")


def list_scheme_names():
    """Schemes under cache/negative_ratio_ablation with a results folder, sorted."""
    return sorted(scheme_name for scheme_name in os.listdir(scheme_layout.SCHEME_ROOT_DIR)
                  if os.path.isdir(scheme_layout.build_result_dir(scheme_name)))


def list_method_names(scheme_name):
    """Result folders of the scheme that hold saved folds: first in method_registry.DEFAULT_METHOD_ORDER (by their score
    folder name), then the others sorted."""
    result_dir = scheme_layout.build_result_dir(scheme_name)
    saved_method_names = {method_name for method_name in os.listdir(result_dir)
                          if glob.glob(os.path.join(result_dir, method_name, f"{method_name}_*_seed*_fold*.json"))}
    registry_order = [method_registry.METHODS[method_name].score_method_name
                      for method_name in method_registry.DEFAULT_METHOD_ORDER]
    return ([method_name for method_name in registry_order if method_name in saved_method_names] +
            sorted(saved_method_names - set(registry_order)))


def list_fold_inputs(scheme_name):
    """{split_name: [fold_number, ...]} of the scheme's fold input files, sorted."""
    fold_numbers_by_split = {}
    for file_name in sorted(os.listdir(scheme_layout.build_fold_input_dir(scheme_name))):
        file_name_match = FOLD_INPUT_FILE_PATTERN.fullmatch(file_name)
        if file_name_match:
            fold_numbers_by_split.setdefault(file_name_match["split_name"], []).append(
                int(file_name_match["fold_number"]))
    return {split_name: sorted(fold_numbers) for split_name, fold_numbers in fold_numbers_by_split.items()}


def load_entity_names(split_name):
    """(lncrna_names, disease_names): the row and column names of the split's lncRNA-disease matrix, as numpy arrays."""
    import numpy as np
    import pandas as pd
    lncrna_disease_table = pd.read_csv(os.path.join(scheme_layout.find_dataset_dir(split_name), split_name,
                                                    "interaction", "lnc_di.csv"), index_col="0")
    return (np.asarray(lncrna_disease_table.index, dtype=str), np.asarray(lncrna_disease_table.columns, dtype=str))


def load_saved_fold_paths(scheme_name, method_name, split_name):
    """{(seed_index, fold_number): npz path} of the method's saved folds on the split (json and npz both present)."""
    method_dir = os.path.join(scheme_layout.build_result_dir(scheme_name), method_name)
    record_name_pattern = re.compile(rf"{re.escape(method_name)}_{re.escape(split_name)}"
                                     rf"_seed(?P<seed_index>\d+)_fold(?P<fold_number>\d+)\.json")
    saved_fold_paths = {}
    for record_path in glob.glob(os.path.join(method_dir, f"{method_name}_{split_name}_seed*_fold*.json")):
        record_name_match = record_name_pattern.fullmatch(os.path.basename(record_path))
        score_path = record_path[:-len(".json")] + ".npz"
        if record_name_match and os.path.exists(score_path):
            saved_fold_paths[(int(record_name_match["seed_index"]), int(record_name_match["fold_number"]))] = score_path
    return saved_fold_paths


def build_scheme_pair_predictions(scheme_name, method_names):
    """(pair_prediction_frame, saved_fold_frame) of one scheme: the rows of <scheme>_pair_predictions.csv.gz and of
    <scheme>_saved_folds.csv (see the module docstring)."""
    import numpy as np
    import pandas as pd
    pair_prediction_frames, saved_fold_rows = [], []
    for split_name, fold_numbers in list_fold_inputs(scheme_name).items():
        saved_fold_paths_by_method = {method_name: load_saved_fold_paths(scheme_name, method_name, split_name)
                                      for method_name in method_names}
        if not any(saved_fold_paths_by_method.values()):
            continue
        lncrna_names, disease_names = load_entity_names(split_name)
        exported_fold_numbers_by_method = {method_name: {} for method_name in method_names}
        for fold_number in fold_numbers:
            fold_seed_indices = sorted({seed_index for saved_fold_paths in saved_fold_paths_by_method.values()
                                        for seed_index, saved_fold_number in saved_fold_paths
                                        if saved_fold_number == fold_number})
            if not fold_seed_indices:
                continue
            fold_input_path = os.path.join(scheme_layout.build_fold_input_dir(scheme_name),
                                           f"{split_name}_fold{fold_number}.npz")
            with np.load(fold_input_path) as fold_inputs:
                n_lncrnas = int(fold_inputs["n_lncrnas"])
                pairs_by_set = {test_set_name: fold_inputs[f"{test_set_name}_pairs"] for test_set_name in TEST_SET_NAMES}
                labels_by_set = {test_set_name: fold_inputs[f"{test_set_name}_labels"]
                                 for test_set_name in TEST_SET_NAMES}
            assert n_lncrnas == len(lncrna_names), f"{split_name}: lnc_di.csv rows differ from the fold inputs"
            for seed_index in fold_seed_indices:
                scores_by_method_set = {}
                for method_name in method_names:
                    score_path = saved_fold_paths_by_method[method_name].get((seed_index, fold_number))
                    if score_path is None:
                        continue
                    with np.load(score_path) as saved_scores:
                        if not all(np.array_equal(saved_scores[f"{test_set_name}_labels"], labels_by_set[test_set_name])
                                   for test_set_name in TEST_SET_NAMES):
                            print(f"  warning: {scheme_name} {method_name} {split_name} seed{seed_index} "
                                  f"fold{fold_number}: saved labels differ from the fold inputs, left out", flush=True)
                            continue
                        for test_set_name in TEST_SET_NAMES:
                            scores_by_method_set[(method_name, test_set_name)] = saved_scores[f"{test_set_name}_scores"]
                    exported_fold_numbers_by_method[method_name].setdefault(seed_index, []).append(fold_number)
                for test_set_name in TEST_SET_NAMES:
                    pairs = pairs_by_set[test_set_name]
                    lncrna_indices, disease_indices = pairs[:, 0].astype(int), pairs[:, 1].astype(int) - n_lncrnas
                    test_set_frame = pd.DataFrame({
                        "scheme": scheme_name, "split": split_name, "seed": seed_index, "fold": fold_number,
                        "test_set": test_set_name, "paper_label": PAPER_LABEL_BY_TEST_SET[test_set_name],
                        "lncrna_index": lncrna_indices, "disease_index": disease_indices,
                        "lncrna_name": lncrna_names[lncrna_indices], "disease_name": disease_names[disease_indices],
                        "label": labels_by_set[test_set_name].astype(int)})
                    for method_name in method_names:
                        test_set_frame[f"{method_name}_score"] = scores_by_method_set.get(
                            (method_name, test_set_name), np.full(len(pairs), np.nan))
                    pair_prediction_frames.append(test_set_frame)
        saved_fold_rows.extend({"split": split_name, "method": method_name, "seed": seed_index,
                                "n_folds": len(exported_fold_numbers),
                                "folds": ",".join(str(fold_number) for fold_number in exported_fold_numbers)}
                               for method_name in method_names
                               for seed_index, exported_fold_numbers
                               in sorted(exported_fold_numbers_by_method[method_name].items()))
    pair_prediction_frame = (pd.concat(pair_prediction_frames, ignore_index=True) if pair_prediction_frames else
                             pd.DataFrame())
    return pair_prediction_frame, pd.DataFrame(saved_fold_rows, columns=["split", "method", "seed", "n_folds", "folds"])


def run_export_pair_predictions(scheme_names, output_dir):
    """Write <scheme>_pair_predictions.csv.gz and <scheme>_saved_folds.csv of every scheme with saved folds."""
    os.makedirs(output_dir, exist_ok=True)
    for scheme_name in scheme_names:
        method_names = list_method_names(scheme_name)
        pair_prediction_frame, saved_fold_frame = build_scheme_pair_predictions(scheme_name, method_names)
        if pair_prediction_frame.empty:
            print(f"{scheme_name}: no saved fold, skipped", flush=True)
            continue
        pair_prediction_path = os.path.join(output_dir, f"{scheme_name}_pair_predictions.csv.gz")
        pair_prediction_frame.to_csv(pair_prediction_path, index=False, compression="gzip")
        saved_fold_frame.to_csv(os.path.join(output_dir, f"{scheme_name}_saved_folds.csv"), index=False)
        n_splits = saved_fold_frame["split"].nunique()
        print(f"{scheme_name}: {len(pair_prediction_frame)} rows, {len(method_names)} methods, {n_splits} "
              f"split{'' if n_splits == 1 else 's'} -> {pair_prediction_path} "
              f"({os.path.getsize(pair_prediction_path) / 2 ** 20:.1f} MB)", flush=True)


if __name__ == "__main__":
    argument_parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    argument_parser.add_argument("schemes", nargs="*", help="scheme names (default: every scheme with a results folder)")
    argument_parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    arguments = argument_parser.parse_args()
    run_export_pair_predictions(arguments.schemes or list_scheme_names(), arguments.output_dir)
