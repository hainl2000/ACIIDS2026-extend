"""Leaf splits of the five direct-annotation datasets after the true-path completion of their labels (project
environment): the sensitivity variant of the choice not to complete them.

    python negative_ratio_ablation/build_completed_leaf_splits.py [<dataset>_leaf ...] [--rebuild]
      -> <dataset dir>/<dataset>_completed_leaf/   next to <dataset>_leaf (data/our_dataset or data/paper_datasets)
         negative_ratio_ablation/external/old_repo/our_dataset/<dataset>_completed_leaf   link for the old repo's
                                                   baselines (made when external/old_repo/our_dataset exists)

Default: every split of scheme_layout.DIRECT_ANNOTATION_LEAF_SPLIT_NAMES. A split already built is kept, and only its
link is checked; --rebuild builds it again (the folder is replaced only if this script built it).

The variant is leaf_splits.build_leaf_split on the same inputs as <dataset>_leaf with is_closed_under_ontology=True,
as the Fu split: each labelled (lncRNA, disease) pair labels every Disease-Ontology ancestor of the disease too
(index/implicit_added.npy), and lnc_di.csv holds the completed labels. Every other file (basic/, lnc_mi.csv, mi_di.csv,
multi_similarities/, provenance/) is copied unchanged. The completion adds ancestors, never descendants, so the leaves
are those of <dataset>_leaf, and the leaves are dealt into folds by the first draw of the same seed: every fold has the
same test leaves (and validation leaves) as <dataset>_leaf, checked here. What changes: the labelled ancestors that a
test leaf takes along into the test set, the training graph, and the negatives drawn after the leaves. The unlabelled
ancestors of training leaves are no longer excluded from the test negatives, since none is left unlabelled.

After the build, run the methods with run_ablation.py --splits completed (it builds the scheme's test negatives and
fold inputs of the new splits first).
"""
import argparse
import json
import os
import shutil
import sys

ABLATION_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ABLATION_DIR)
import scheme_layout  # noqa: E402

OLD_REPO_SPLIT_LINK_DIR = os.path.join(ABLATION_DIR, "external", "old_repo", "our_dataset")
COMPLETED_SPLIT_LABEL = "leaf (P2x)"     # the label test_negative_schemes.py reads as "closed under the ontology"
DIRECT_ANNOTATION_SPLIT_LABEL = "leaf (P2x, no DO closure)"


def load_disease_doids(split_dir, disease_names):
    """DOID or None per disease column of lnc_di.csv: basic/disease.csv's doid column for a published dataset (its
    columns are published names), else the column names themselves (our splits name diseases by DOID)."""
    import pandas as pd
    disease_table_path = os.path.join(split_dir, "basic", "disease.csv")
    with open(disease_table_path) as disease_file:
        has_doid_table = disease_file.readline().strip().startswith("name,doid")
    if not has_doid_table:
        return list(disease_names)
    disease_doids = [disease_doid if isinstance(disease_doid, str) else None
                     for disease_doid in pd.read_csv(disease_table_path)["doid"]]
    assert len(disease_doids) == len(disease_names), f"{disease_table_path}: one row per lnc_di.csv column expected"
    return disease_doids


def link_split_into_old_repo(split_name, split_dir):
    """The relative link external/old_repo/our_dataset/<split> -> split_dir that the old repo's baselines read, as
    prepare_external_code.py makes for the six leaf splits; nothing when external/old_repo/our_dataset is absent."""
    if not os.path.isdir(OLD_REPO_SPLIT_LINK_DIR):
        print(f"  no {OLD_REPO_SPLIT_LINK_DIR}: the old repo's baselines cannot read {split_name}", flush=True)
        return
    link_path = os.path.join(OLD_REPO_SPLIT_LINK_DIR, split_name)
    link_target = os.path.relpath(split_dir, OLD_REPO_SPLIT_LINK_DIR)
    if os.path.islink(link_path) and os.readlink(link_path) == link_target:
        return
    assert not os.path.exists(link_path) or os.path.islink(link_path), f"{link_path} exists and is not a link"
    if os.path.lexists(link_path):
        os.remove(link_path)
    os.symlink(link_target, link_path)
    print(f"  linked {link_path} -> {link_target}", flush=True)


def build_completed_leaf_split(leaf_split_name, disease_ontology_graph, is_rebuilding):
    """Write <dataset>_completed_leaf of leaf_split_name (see the module docstring); returns its folder."""
    import numpy as np
    import pandas as pd

    import leaf_splits

    dataset_dir = scheme_layout.find_dataset_dir(leaf_split_name)
    source_dir = os.path.join(dataset_dir, leaf_split_name)
    completed_split_name = scheme_layout.build_completed_leaf_split_name(leaf_split_name)
    completed_split_dir = os.path.join(dataset_dir, completed_split_name)
    completed_report_path = os.path.join(completed_split_dir, "index", "split_report.json")
    if os.path.exists(completed_split_dir) and not is_rebuilding:
        print(f"{completed_split_name}: kept ({completed_split_dir})", flush=True)
        link_split_into_old_repo(completed_split_name, completed_split_dir)
        return completed_split_dir
    with open(os.path.join(source_dir, "index", "split_report.json")) as report_file:
        source_report = json.load(report_file)
    assert source_report["split"] == DIRECT_ANNOTATION_SPLIT_LABEL and source_report["implicit_added"] == 0, \
        f"{leaf_split_name} is not a direct-annotation leaf split: {source_report['split']}"

    lncrna_disease_table = pd.read_csv(os.path.join(source_dir, "interaction", "lnc_di.csv"), index_col="0")
    recorded_adjacency = lncrna_disease_table.to_numpy().astype(int)
    lncrna_mirna_adjacency = pd.read_csv(os.path.join(source_dir, "interaction", "lnc_mi.csv"),
                                         index_col="0").to_numpy(float)
    mirna_disease_adjacency = pd.read_csv(os.path.join(source_dir, "interaction", "mi_di.csv"),
                                          index_col="0").to_numpy(float)
    disease_semantic_similarity = np.load(os.path.join(source_dir, "multi_similarities", "di_semantic_similarity.npy"))
    disease_ancestor_matrix = leaf_splits.build_disease_ancestor_matrix_from_doids(
        load_disease_doids(source_dir, lncrna_disease_table.columns), disease_ontology_graph)
    completed_leaf_split = leaf_splits.build_leaf_split(recorded_adjacency, disease_ancestor_matrix,
                                                        lncrna_mirna_adjacency, mirna_disease_adjacency,
                                                        disease_semantic_similarity, is_closed_under_ontology=True)

    source_leaf_pairs_with_fold = np.load(os.path.join(source_dir, "index", "leaves.npy"))
    assert np.array_equal(completed_leaf_split.leaf_pairs_with_fold, source_leaf_pairs_with_fold), \
        f"{completed_split_name}: its leaves or their folds differ from {leaf_split_name} (another Disease Ontology?)"
    source_validation_groups = np.load(os.path.join(source_dir, "index", "val5foldsidx.npy"), allow_pickle=True)
    completed_adjacency = completed_leaf_split.completed_lncrna_disease_adjacency
    assert (completed_adjacency >= recorded_adjacency).all()
    assert int((completed_adjacency - recorded_adjacency).sum()) == len(completed_leaf_split.implicit_positive_pairs)

    if os.path.exists(completed_split_dir):
        with open(completed_report_path) as report_file:
            assert json.load(report_file).get("completed_from") == leaf_split_name, \
                f"{completed_split_dir} was not built by this script: remove it by hand"
        shutil.rmtree(completed_split_dir)
    building_dir = completed_split_dir + ".building"
    shutil.rmtree(building_dir, ignore_errors=True)
    shutil.copytree(source_dir, building_dir, ignore=shutil.ignore_patterns("index", ".DS_Store"))
    pd.DataFrame(completed_adjacency, index=pd.Index(lncrna_disease_table.index, name="0"),
                 columns=lncrna_disease_table.columns).to_csv(os.path.join(building_dir, "interaction", "lnc_di.csv"))
    completed_leaf_split.split_report = {
        "source": source_report["source"], "split": COMPLETED_SPLIT_LABEL, "completed_from": leaf_split_name,
        "labels": "true-path completion of the recorded labels (build_completed_leaf_splits.py)",
        "recorded_labels": int(recorded_adjacency.sum()), **completed_leaf_split.split_report}
    os.makedirs(os.path.join(building_dir, "index"))
    leaf_splits.write_leaf_split_index(completed_leaf_split, os.path.join(building_dir, "index"))
    os.rename(building_dir, completed_split_dir)

    test_leaf_counts = [int((source_leaf_pairs_with_fold[:, 2] == fold_index).sum())
                        for fold_index in range(leaf_splits.N_LEAF_SPLIT_FOLDS)]
    source_test_counts = [fold_report["test_pos"] for fold_report in source_report["folds"]]
    completed_test_counts = [fold_report["test_pos"] for fold_report in completed_leaf_split.split_report["folds"]]
    validation_counts = [(len(source_group["pos_pairs"]), len(completed_group["pos_pairs"])) for source_group,
                         completed_group in zip(source_validation_groups, completed_leaf_split.validation_groups)]
    print(f"{completed_split_name}: {int(recorded_adjacency.sum())} recorded + "
          f"{len(completed_leaf_split.implicit_positive_pairs)} completed labels, "
          f"{completed_leaf_split.split_report['leaves']} leaves (as {leaf_split_name}); test leaves per fold "
          f"{test_leaf_counts}; test positives per fold {source_test_counts} -> {completed_test_counts}; validation "
          f"positives per fold {[source for source, _ in validation_counts]} -> "
          f"{[completed for _, completed in validation_counts]} -> {completed_split_dir}", flush=True)
    link_split_into_old_repo(completed_split_name, completed_split_dir)
    return completed_split_dir


def run_build_completed_leaf_splits(leaf_split_names, is_rebuilding):
    import disease_ontology
    unknown_split_names = set(leaf_split_names) - set(scheme_layout.DIRECT_ANNOTATION_LEAF_SPLIT_NAMES)
    assert not unknown_split_names, (f"not a direct-annotation leaf split: {sorted(unknown_split_names)}; choose "
                                     f"among {scheme_layout.DIRECT_ANNOTATION_LEAF_SPLIT_NAMES}")
    disease_ontology_graph = disease_ontology.load_disease_ontology_graph()
    for leaf_split_name in leaf_split_names:
        build_completed_leaf_split(leaf_split_name, disease_ontology_graph, is_rebuilding)


if __name__ == "__main__":
    argument_parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    argument_parser.add_argument("splits", nargs="*", default=list(scheme_layout.DIRECT_ANNOTATION_LEAF_SPLIT_NAMES),
                                 help="<dataset>_leaf splits to complete (default: the five direct-annotation ones)")
    argument_parser.add_argument("--rebuild", action="store_true", help="build again a split already built")
    arguments = argument_parser.parse_args()
    sys.path.insert(0, scheme_layout.REPOSITORY_ROOT)
    os.chdir(scheme_layout.REPOSITORY_ROOT)
    run_build_completed_leaf_splits(arguments.splits, arguments.rebuild)
