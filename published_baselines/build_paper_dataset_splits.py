"""Write the five published datasets in our split format and their leaf splits with U / D / H test negatives.

    python published_baselines/build_paper_dataset_splits.py                     every dataset of PAPER_DATASET_NAMES
    python published_baselines/build_paper_dataset_splits.py mndr_benchmark ...  chosen datasets
    python published_baselines/build_paper_dataset_splits.py --check-old-splits  rebuild our dataset1_v2026_leaf and
        dataset2_v2026_leaf from the old repo's sources with leaf_splits.py and compare every index file with
        data/our_dataset/<split>/index/ (they must be equal)

Output, under data/paper_datasets/:
  <dataset>/       basic/ (lncRNA.csv, miRNA.csv, disease.csv: name, doid, doid_mapping_rule), interaction/ (lnc_di.csv,
                   lnc_mi.csv, mi_di.csv), multi_similarities/ (di_semantic_similarity.npy = the dataset's own disease
                   semantic similarity, mi_func_similarity.npy, mi_gip_similarity.npy), the labels as published.
                   fu_benchmark keeps its own 495 miRNAs; the four MeSH-named datasets get the miRNA layer of
                   public_mirna_links.py (the miRNA families of ENCORI and HMDD v4.0 linked to the dataset), with
                   provenance/lnc_mi_edges.csv, provenance/mi_di_edges.csv and build_report.txt
  <dataset>_leaf/  the same, lnc_di.csv after the true-path completion (fu_benchmark only, as our dataset1_v2026_leaf),
                   and index/ written by leaf_splits.write_leaf_split_index (MIX is drawn at evaluation time by
                   dataset_files.build_pairs_by_set from U, D and H)
"""
import os
import shutil
import sys
import tempfile

REPOSITORY_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, REPOSITORY_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPOSITORY_ROOT)

import numpy as np
import pandas as pd

import config
import disease_ontology
import leaf_splits
import paper_datasets
import public_mirna_links

OLD_SPLIT_SOURCES = {"dataset1_v2026_leaf": ("dataset1_v2026", True), "dataset2_v2026_leaf": ("dataset2_v2026", False)}


def _write_adjacency_csv(adjacency, row_names, column_names, path):
    """A 0/1 matrix in the format of our interaction/ files (index column "0")."""
    labelled_frame = pd.DataFrame(np.asarray(adjacency).astype(int), index=pd.Index(row_names, name="0"),
                                  columns=column_names)
    labelled_frame.to_csv(path)


def write_paper_dataset_folder(paper_dataset, dataset_dir, lncrna_disease_adjacency):
    """basic/, interaction/ and multi_similarities/ of one dataset folder."""
    for subfolder_name in ("basic", "interaction", "multi_similarities", "provenance"):
        os.makedirs(f"{dataset_dir}/{subfolder_name}", exist_ok=True)
    pd.DataFrame({"name": paper_dataset.lncrna_names}).to_csv(f"{dataset_dir}/basic/lncRNA.csv", index=False)
    pd.DataFrame({"name": paper_dataset.mirna_names}, dtype=str).to_csv(f"{dataset_dir}/basic/miRNA.csv", index=False)
    pd.DataFrame({"name": paper_dataset.disease_names, "doid": paper_dataset.disease_doids,
                  "doid_mapping_rule": paper_dataset.doid_mapping_rules}).to_csv(f"{dataset_dir}/basic/disease.csv",
                                                                                index=False)
    _write_adjacency_csv(lncrna_disease_adjacency, paper_dataset.lncrna_names, paper_dataset.disease_names,
                         f"{dataset_dir}/interaction/lnc_di.csv")
    _write_adjacency_csv(paper_dataset.lncrna_mirna_adjacency, paper_dataset.lncrna_names, paper_dataset.mirna_names,
                         f"{dataset_dir}/interaction/lnc_mi.csv")
    _write_adjacency_csv(paper_dataset.mirna_disease_adjacency, paper_dataset.mirna_names, paper_dataset.disease_names,
                         f"{dataset_dir}/interaction/mi_di.csv")
    np.save(f"{dataset_dir}/multi_similarities/di_semantic_similarity.npy", paper_dataset.disease_semantic_similarity)
    if paper_dataset.dataset_name == "fu_benchmark":
        for file_name in ("mi_func_similarity.npy", "mi_gip_similarity.npy"):
            shutil.copy(f"{paper_datasets.OLD_REPO_DATASET_DIR}/dataset1/multi_similarities/{file_name}",
                        f"{dataset_dir}/multi_similarities/{file_name}")
    else:
        mirna_layer = paper_dataset.mirna_layer
        np.save(f"{dataset_dir}/multi_similarities/mi_func_similarity.npy", mirna_layer.mirna_functional_similarity)
        np.save(f"{dataset_dir}/multi_similarities/mi_gip_similarity.npy", mirna_layer.mirna_gip_similarity)
        mirna_layer.lncrna_mirna_edges.to_csv(f"{dataset_dir}/provenance/lnc_mi_edges.csv", index=False)
        mirna_layer.mirna_disease_edges.to_csv(f"{dataset_dir}/provenance/mi_di_edges.csv", index=False)
        with open(f"{dataset_dir}/build_report.txt", "w") as report_file:
            report_file.write(public_mirna_links.__doc__ + "\n" + "\n".join(mirna_layer.build_report) + "\n")


def attach_public_mirna_layer(paper_dataset, mirna_sources):
    """Give a MeSH-named dataset the miRNA layer of public_mirna_links (fu_benchmark keeps its own); returns the
    number of public miRNA families outside ours that would link to both a lncRNA and a disease of the dataset."""
    mirna_family_keys, encori_records, hmdd_records, canonicalize_symbol, our_mirna_family_keys = mirna_sources
    mirna_layer = public_mirna_links.build_mirna_layer(
        paper_dataset.lncrna_names, paper_dataset.disease_names, paper_dataset.disease_doids,
        paper_dataset.disease_semantic_similarity, mirna_family_keys, encori_records, hmdd_records, canonicalize_symbol)
    paper_dataset.mirna_layer = mirna_layer
    paper_dataset.mirna_names = mirna_layer.mirna_names
    paper_dataset.lncrna_mirna_adjacency = mirna_layer.lncrna_mirna_adjacency
    paper_dataset.mirna_disease_adjacency = mirna_layer.mirna_disease_adjacency
    n_public_families_outside_ours = public_mirna_links.count_public_families_outside_ours(
        paper_dataset.lncrna_names, paper_dataset.disease_names, paper_dataset.disease_doids, our_mirna_family_keys,
        encori_records, hmdd_records, canonicalize_symbol)
    n_kept_families_in_ours = len(set(mirna_layer.mirna_names) & set(our_mirna_family_keys))
    mirna_layer.build_report.append(f"kept families also in our Fu + Zhou miRNAs: {n_kept_families_in_ours}; public "
                                    f"families outside ours linked to a lncRNA and a disease of this dataset: "
                                    f"{n_public_families_outside_ours}")


def run_paper_dataset_splits(dataset_names, disease_ontology_graph):
    """Write <dataset>/ and <dataset>_leaf/ of every dataset name; print one summary line per dataset."""
    encori_records, hmdd_records = public_mirna_links.load_encori_lncrna_mirna_records(), public_mirna_links.load_hmdd_records()
    our_mirna_family_keys = public_mirna_links.load_our_mirna_family_keys()
    mirna_family_keys = (public_mirna_links.load_public_mirna_family_keys(encori_records, hmdd_records)
                         if public_mirna_links.MIRNA_NODE_SOURCE == "public_databases" else our_mirna_family_keys)
    mirna_sources = (mirna_family_keys, encori_records, hmdd_records, public_mirna_links.load_hgnc_symbol_canonicalizer(),
                     our_mirna_family_keys)
    for dataset_name in dataset_names:
        paper_dataset = paper_datasets.load_paper_dataset(dataset_name, disease_ontology_graph)
        if dataset_name != "fu_benchmark":
            attach_public_mirna_layer(paper_dataset, mirna_sources)
            print(f"{dataset_name} miRNA layer: " + " | ".join(paper_dataset.mirna_layer.build_report), flush=True)
        raw_dataset_dir = f"{paper_datasets.PAPER_DATASET_DIR}/{dataset_name}"
        leaf_dataset_dir = f"{paper_datasets.PAPER_DATASET_DIR}/{dataset_name}_leaf"
        for dataset_dir in (raw_dataset_dir, leaf_dataset_dir):
            shutil.rmtree(dataset_dir, ignore_errors=True)
        write_paper_dataset_folder(paper_dataset, raw_dataset_dir, paper_dataset.lncrna_disease_adjacency)
        disease_ancestor_matrix = leaf_splits.build_disease_ancestor_matrix_from_doids(paper_dataset.disease_doids,
                                                                                         disease_ontology_graph)
        leaf_split = leaf_splits.build_leaf_split(
            paper_dataset.lncrna_disease_adjacency, disease_ancestor_matrix, paper_dataset.lncrna_mirna_adjacency,
            paper_dataset.mirna_disease_adjacency, paper_dataset.disease_semantic_similarity,
            paper_dataset.is_closed_under_ontology)
        leaf_split.split_report = {"source": dataset_name,
                                   "split": "leaf (P2x)" if paper_dataset.is_closed_under_ontology
                                   else "leaf (P2x, no DO closure)", **leaf_split.split_report}
        write_paper_dataset_folder(paper_dataset, leaf_dataset_dir, leaf_split.completed_lncrna_disease_adjacency)
        os.makedirs(f"{leaf_dataset_dir}/index")
        leaf_splits.write_leaf_split_index(leaf_split, f"{leaf_dataset_dir}/index")
        test_positive_counts = [fold_report["test_pos"] for fold_report in leaf_split.split_report["folds"]]
        print(f"{dataset_name}: {int(paper_dataset.lncrna_disease_adjacency.sum())} labelled + "
              f"{leaf_split.split_report['implicit_added']} completed positives, {leaf_split.split_report['leaves']} "
              f"leaves, test positives per fold {test_positive_counts} -> {leaf_dataset_dir}", flush=True)


def _are_index_arrays_equal(first_array, second_array):
    """Equality of two index arrays, including the object arrays of per-fold dicts."""
    if first_array.dtype != object:
        return first_array.shape == second_array.shape and np.array_equal(first_array, second_array)
    if first_array.shape != second_array.shape:
        return False
    for first_entry, second_entry in zip(first_array, second_array):
        if first_entry.keys() != second_entry.keys():
            return False
        for key in first_entry:
            if (first_entry[key] is None) != (second_entry[key] is None):
                return False
            if first_entry[key] is not None and not np.array_equal(first_entry[key], second_entry[key]):
                return False
    return True


def run_old_split_check(disease_ontology_graph):
    """Rebuild OLD_SPLIT_SOURCES with leaf_splits.py and compare every index/*.npy file and the split report numbers
    with data/our_dataset/<split>/index/."""
    import json
    is_every_file_equal = True
    for split_name, (source_name, is_closed_under_ontology) in OLD_SPLIT_SOURCES.items():
        source_dir = f"{paper_datasets.OLD_REPO_DATASET_DIR}/{source_name}"
        lncrna_disease_frame = pd.read_csv(f"{source_dir}/interaction/lnc_di.csv", index_col="0")
        lncrna_mirna_adjacency = pd.read_csv(f"{source_dir}/interaction/lnc_mi.csv", index_col="0").to_numpy(float)
        mirna_disease_adjacency = pd.read_csv(f"{source_dir}/interaction/mi_di.csv", index_col="0").to_numpy(float)
        disease_semantic_similarity = np.load(f"{source_dir}/multi_similarities/di_semantic_similarity.npy")
        disease_ancestor_matrix = leaf_splits.build_disease_ancestor_matrix_from_doids(
            list(lncrna_disease_frame.columns), disease_ontology_graph)
        assert np.array_equal(disease_ancestor_matrix, disease_ontology.build_disease_ancestor_matrix(
            list(lncrna_disease_frame.columns), disease_ontology_graph))
        leaf_split = leaf_splits.build_leaf_split(lncrna_disease_frame.to_numpy(), disease_ancestor_matrix,
                                                  lncrna_mirna_adjacency, mirna_disease_adjacency,
                                                  disease_semantic_similarity, is_closed_under_ontology)
        with tempfile.TemporaryDirectory() as rebuilt_index_dir:
            leaf_splits.write_leaf_split_index(leaf_split, rebuilt_index_dir)
            reference_index_dir = f"{config.DATASET_DIR}/{split_name}/index"
            for file_name in sorted(os.listdir(rebuilt_index_dir)):
                if file_name.endswith(".npy"):
                    is_equal = _are_index_arrays_equal(np.load(f"{rebuilt_index_dir}/{file_name}", allow_pickle=True),
                                                       np.load(f"{reference_index_dir}/{file_name}", allow_pickle=True))
                else:
                    with open(f"{rebuilt_index_dir}/{file_name}") as rebuilt_file, \
                            open(f"{reference_index_dir}/{file_name}") as reference_file:
                        reference_report = json.load(reference_file)
                        is_equal = json.load(rebuilt_file) == {key: reference_report[key] for key in reference_report
                                                               if key not in ("source", "split")}
                is_every_file_equal &= is_equal
                print(f"  {split_name}/index/{file_name}: {'equal' if is_equal else 'DIFFERENT'}", flush=True)
        reference_completed_adjacency = pd.read_csv(f"{config.DATASET_DIR}/{split_name}/interaction/lnc_di.csv",
                                                    index_col="0").to_numpy()
        is_equal = np.array_equal(leaf_split.completed_lncrna_disease_adjacency, reference_completed_adjacency)
        is_every_file_equal &= is_equal
        print(f"  {split_name}/interaction/lnc_di.csv: {'equal' if is_equal else 'DIFFERENT'}", flush=True)
    print("every file equal" if is_every_file_equal else "SOME FILES DIFFER", flush=True)
    return is_every_file_equal


if __name__ == "__main__":
    disease_ontology_graph = disease_ontology.load_disease_ontology_graph()
    if "--check-old-splits" in sys.argv:
        sys.exit(0 if run_old_split_check(disease_ontology_graph) else 1)
    chosen_dataset_names = [argument for argument in sys.argv[1:] if not argument.startswith("--")]
    run_paper_dataset_splits(chosen_dataset_names or paper_datasets.PAPER_DATASET_NAMES, disease_ontology_graph)
