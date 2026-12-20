"""The datasets of the five published baselines, read from the authors' repositories, with their diseases mapped to
Disease Ontology ids.

Five distinct datasets (checked: LDA-VGHB and LDA-GARB ship the same two association and similarity matrices, and the
GCHIRFLDA dataset is exactly the original Fu benchmark of our dataset1: same lncRNA order, same three matrices):
  fu_benchmark             GCHIRFLDA, MVIGCN   240 lncRNAs, 412 diseases, 495 miRNAs; diseases named by the Disease
                                               Ontology, labels propagated to ancestors (as our dataset1)
  lncrnadisease_benchmark  LDA-VGHB data1, LDA-GARB Dataset 1 (lncRNADisease)   82 x 157, MeSH disease names
  mndr_benchmark           LDA-VGHB data2, LDA-GARB Dataset 2 (MNDR)            89 x 190, MeSH disease names
  hgcmlda_dataset1         HGCMLDA Dataset1 (LncRNADisease v2.0 + Lnc2Cancer v3.0) 861 x 253, MeSH disease names
  hgcmlda_dataset2         HGCMLDA Dataset2 (MNDR v3.0)                          2853 x 310, MeSH disease names

Disease -> DOID (MeSH-named datasets), first rule that applies:
  do_name           the name equals a Disease Ontology term name (case-insensitive)
  do_exact_synonym  the name equals an EXACT synonym of a term
  mesh_xref         the name is a MeSH heading or entry term (MeSH 2026 descriptors) of a descriptor that a term cross-
                    references (xref MESH:<id>); among several terms, the one named like the heading or one of its entry
                    terms, else the one that is an ancestor of most of the others, else the lowest id
  mesh_entry_term   an entry term of the descriptor equals a term name or EXACT synonym
  curated_table     the curated name -> DOID table of NKHTrẻ2026/Dataset/DatasetCuration/disease_doid_mapping.csv
  unmapped          none of the above: no DOID (no ancestors in the leaf split)
fu_benchmark takes the DOIDs of our dataset1 (rule "our_dataset1").
"""
import gzip
import os
import pickle
import re
import xml.etree.ElementTree as ElementTree
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import pandas as pd

import config

# ------------------------------------------------------------------ inputs outside the repository (env overrides)
PUBLISHED_CODE_DIR = os.environ.get("ACIIDS_PUBLISHED_CODE_DIR", "../../lncRNA-disease")
CURATION_DATASET_DIR = os.environ.get("ACIIDS_CURATION_DATASET_DIR", "../NKHTrẻ2026/Dataset")
OLD_REPO_DATASET_DIR = os.environ.get("ACIIDS_OLD_REPO_DATASET_DIR", "../ACIIDS2026/our_dataset")
MESH_DESCRIPTOR_PATH = f"{CURATION_DATASET_DIR}/MeSH/desc2026.gz"
CURATED_DISEASE_DOID_TABLE_PATH = f"{CURATION_DATASET_DIR}/DatasetCuration/disease_doid_mapping.csv"
PAPER_DATASET_DIR = "./data/paper_datasets"

HGCMLDA_DIR = f"{PUBLISHED_CODE_DIR}/HGCMLDA/[2025]HGCMLDA"
VGHB_DIR = f"{PUBLISHED_CODE_DIR}/[2026]LDA-VGHB/LDA-VGHB"
GARB_DIR = f"{PUBLISHED_CODE_DIR}/[2025]LDA-LDAGARB-GraphAutoencoder-Noise-Robust-Gradient-Boosting"
GCHIRFLDA_DIR = f"{PUBLISHED_CODE_DIR}/[2022]GCHIRFLDA/GCHIRFLDA"
MVIGCN_DIR = f"{PUBLISHED_CODE_DIR}/[2025]MVIGCN"

PAPER_DATASET_NAMES = ("fu_benchmark", "lncrnadisease_benchmark", "mndr_benchmark", "hgcmlda_dataset1",
                       "hgcmlda_dataset2")


@dataclass
class PaperDataset:
    """One published dataset. lncrna_disease_adjacency: (n_lncrnas, n_diseases) 0/1; lncrna_mirna_adjacency
    (n_lncrnas, n_mirnas) and mirna_disease_adjacency (n_mirnas, n_diseases), n_mirnas = 0 as published for the four
    MeSH-named datasets (public_mirna_links.build_mirna_layer adds their miRNA layer); disease_semantic_similarity:
    (n_diseases, n_diseases), the one the dataset ships (fu_benchmark: our dataset1's Disease-Ontology semantic
    similarity, GCHIRFLDA ships none); disease_doids: one DOID or None per disease; doid_mapping_rules: the rule that
    gave each DOID (module docstring); mirna_layer: the public_mirna_links.MirnaLayer added to a MeSH-named dataset,
    else None."""
    dataset_name: str
    description: str
    used_by: str
    disease_vocabulary: str
    is_closed_under_ontology: bool
    lncrna_names: list
    disease_names: list
    mirna_names: list
    lncrna_disease_adjacency: np.ndarray
    lncrna_mirna_adjacency: np.ndarray
    mirna_disease_adjacency: np.ndarray
    disease_semantic_similarity: np.ndarray
    disease_doids: list = field(default_factory=list)
    doid_mapping_rules: list = field(default_factory=list)
    mirna_layer: object = None


# ------------------------------------------------------------------ readers of the authors' files
def _read_labelled_excel_matrix(path):
    """(row names, column names, values) of an .xls matrix with names in the first row and column (names stripped:
    five disease names of the lncRNADisease association file end with a space that its similarity file lacks)."""
    labelled_frame = pd.read_excel(path, header=0, index_col=0)
    return ([str(name).strip() for name in labelled_frame.index],
            [str(name).strip() for name in labelled_frame.columns], labelled_frame.to_numpy(dtype=np.float64))


def _load_vghb_dataset(data_folder_name, file_stem):
    """(lncrna_names, disease_names, lncrna_disease_adjacency, disease_semantic_similarity) of LDA-VGHB data1 / data2."""
    lncrna_names, disease_names, lncrna_disease_adjacency = _read_labelled_excel_matrix(
        f"{VGHB_DIR}/{data_folder_name}/{file_stem}-lncRNA-disease associations matrix.xls")
    similarity_row_names, similarity_column_names, disease_semantic_similarity = _read_labelled_excel_matrix(
        f"{VGHB_DIR}/{data_folder_name}/{file_stem}-disease semantic similarity matrix.xls")
    assert similarity_row_names == disease_names and similarity_column_names == disease_names
    return lncrna_names, disease_names, lncrna_disease_adjacency, disease_semantic_similarity


def _load_hgcmlda_dataset(code_folder_name, data_folder_name):
    """(lncrna_names, disease_names, lncrna_disease_adjacency, disease_semantic_similarity) of HGCMLDA Dataset1 / 2."""
    data_dir = f"{HGCMLDA_DIR}/{code_folder_name}/{data_folder_name}"
    lncrna_names = [str(name).strip() for name in pd.read_excel(f"{data_dir}/lncRNA_name.xlsx", header=None)[0]]
    disease_names = [str(name).strip() for name in pd.read_excel(f"{data_dir}/disease_name.xlsx", header=None)[0]]
    lncrna_disease_adjacency = np.loadtxt(f"{data_dir}/LDA.txt", dtype=np.float64)
    disease_semantic_similarity = np.loadtxt(f"{data_dir}/DSS.txt", dtype=np.float64)
    assert lncrna_disease_adjacency.shape == (len(lncrna_names), len(disease_names))
    return lncrna_names, disease_names, lncrna_disease_adjacency, disease_semantic_similarity


def load_hgcmlda_lncrna_functional_similarity(dataset_name):
    """(n_lncrnas, n_lncrnas) LFS.txt of an HGCMLDA dataset (Dataset2 ships it zipped)."""
    if dataset_name == "hgcmlda_dataset1":
        return np.loadtxt(f"{HGCMLDA_DIR}/data_and_code_for_Dataset1/LDA_data/LFS.txt", dtype=np.float64)
    with zipfile.ZipFile(f"{HGCMLDA_DIR}/data_and_code_for_Dataset2/LDA_data2/LFS.zip") as lfs_archive:
        with lfs_archive.open("LFS.txt") as lfs_file:
            return np.loadtxt(lfs_file, dtype=np.float64)


def _load_fu_benchmark():
    """The GCHIRFLDA dataset (= the original Fu benchmark of our dataset1, checked here), with the DOIDs and the
    Disease-Ontology semantic similarity of our dataset1."""
    gchirflda_data_dir = f"{GCHIRFLDA_DIR}/dataset"
    lncrna_disease_adjacency = np.loadtxt(f"{gchirflda_data_dir}/lncRNA_disease_240_412.csv", delimiter=",")
    lncrna_mirna_adjacency = np.loadtxt(f"{gchirflda_data_dir}/lncRNA_miRNA_240_495.csv", delimiter=",")
    mirna_disease_adjacency = np.loadtxt(f"{gchirflda_data_dir}/miRNA_disease_495_412.csv", delimiter=",")
    with open(f"{gchirflda_data_dir}/lncRNAs_240.csv") as lncrna_file:
        lncrna_names = [line.strip() for line in lncrna_file if line.strip()]
    with open(f"{gchirflda_data_dir}/diseases_412.csv") as disease_file:
        disease_names = [line.strip() for line in disease_file if line.strip()]
    dataset1_dir = f"{OLD_REPO_DATASET_DIR}/dataset1"
    dataset1_lncrna_disease_frame = pd.read_csv(f"{dataset1_dir}/interaction/lnc_di.csv", index_col="0")
    dataset1_lncrna_mirna_frame = pd.read_csv(f"{dataset1_dir}/interaction/lnc_mi.csv", index_col="0")
    dataset1_mirna_disease_frame = pd.read_csv(f"{dataset1_dir}/interaction/mi_di.csv", index_col="0")
    assert list(dataset1_lncrna_disease_frame.index) == lncrna_names
    assert np.array_equal(dataset1_lncrna_disease_frame.to_numpy(dtype=float), lncrna_disease_adjacency)
    assert np.array_equal(dataset1_lncrna_mirna_frame.to_numpy(dtype=float), lncrna_mirna_adjacency)
    assert np.array_equal(dataset1_mirna_disease_frame.to_numpy(dtype=float), mirna_disease_adjacency)
    disease_doids = list(dataset1_lncrna_disease_frame.columns)
    mirna_names = [str(name) for name in pd.read_csv(f"{dataset1_dir}/basic/miRNA.csv", header=None)[0]]
    return PaperDataset(
        dataset_name="fu_benchmark",
        description="Fu et al. 2018 benchmark (MFLDA): LncRNADisease + Lnc2Cancer, starBase v2.0, HMDD v2.0",
        used_by="GCHIRFLDA, MVIGCN", disease_vocabulary="Disease Ontology", is_closed_under_ontology=True,
        lncrna_names=lncrna_names, disease_names=disease_names, mirna_names=mirna_names,
        lncrna_disease_adjacency=lncrna_disease_adjacency, lncrna_mirna_adjacency=lncrna_mirna_adjacency,
        mirna_disease_adjacency=mirna_disease_adjacency,
        disease_semantic_similarity=np.load(f"{dataset1_dir}/multi_similarities/di_semantic_similarity.npy"),
        disease_doids=disease_doids, doid_mapping_rules=["our_dataset1"] * len(disease_doids))


def load_paper_dataset(dataset_name, disease_ontology_graph):
    """PaperDataset of one of PAPER_DATASET_NAMES, with its DOIDs."""
    if dataset_name == "fu_benchmark":
        return _load_fu_benchmark()
    if dataset_name in ("lncrnadisease_benchmark", "mndr_benchmark"):
        data_folder_name, file_stem = (("data1", "lncRNADisease") if dataset_name == "lncrnadisease_benchmark"
                                       else ("data2", "MNDR"))
        lncrna_names, disease_names, lncrna_disease_adjacency, disease_semantic_similarity = _load_vghb_dataset(
            data_folder_name, file_stem)
        description = {"lncrnadisease_benchmark": "LncRNADisease (Peng et al. preprocessing, [64] of LDA-VGHB)",
                       "mndr_benchmark": "MNDR v2.0 (Peng et al. preprocessing, [64] of LDA-VGHB)"}[dataset_name]
        used_by = {"lncrnadisease_benchmark": "LDA-VGHB (data1), LDA-GARB (Dataset 1)",
                   "mndr_benchmark": "LDA-VGHB (data2), LDA-GARB (Dataset 2)"}[dataset_name]
    else:
        code_folder_name, data_folder_name = (("data_and_code_for_Dataset1", "LDA_data")
                                              if dataset_name == "hgcmlda_dataset1"
                                              else ("data_and_code_for_Dataset2", "LDA_data2"))
        lncrna_names, disease_names, lncrna_disease_adjacency, disease_semantic_similarity = _load_hgcmlda_dataset(
            code_folder_name, data_folder_name)
        description = {"hgcmlda_dataset1": "HGCMLDA Dataset1 (Li et al.; LncRNADisease v2.0 + Lnc2Cancer v3.0)",
                       "hgcmlda_dataset2": "HGCMLDA Dataset2 (Zhang et al.; MNDR v3.0)"}[dataset_name]
        used_by = {"hgcmlda_dataset1": "HGCMLDA (Dataset1)", "hgcmlda_dataset2": "HGCMLDA (Dataset2)"}[dataset_name]
    disease_doids, doid_mapping_rules = map_mesh_disease_names_to_doids(disease_names, disease_ontology_graph)
    n_lncrnas, n_diseases = lncrna_disease_adjacency.shape
    return PaperDataset(
        dataset_name=dataset_name, description=description, used_by=used_by, disease_vocabulary="MeSH",
        is_closed_under_ontology=False, lncrna_names=lncrna_names, disease_names=disease_names, mirna_names=[],
        lncrna_disease_adjacency=lncrna_disease_adjacency, lncrna_mirna_adjacency=np.zeros((n_lncrnas, 0)),
        mirna_disease_adjacency=np.zeros((0, n_diseases)), disease_semantic_similarity=disease_semantic_similarity,
        disease_doids=disease_doids, doid_mapping_rules=doid_mapping_rules)


# ------------------------------------------------------------------ disease names -> DOIDs
def _load_mesh_descriptor_terms():
    """(descriptor_ids_by_term, entry_terms_by_descriptor_id): lower-cased heading / entry term -> MeSH descriptor ids,
    and descriptor id -> its lower-cased terms. Parsed once from MESH_DESCRIPTOR_PATH and cached in CACHE_DIR."""
    cache_path = f"{config.CACHE_DIR}/mesh_descriptor_terms_desc2026.pkl"
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as cache_file:
            return pickle.load(cache_file)
    descriptor_ids_by_term, entry_terms_by_descriptor_id = defaultdict(set), defaultdict(set)
    with gzip.open(MESH_DESCRIPTOR_PATH) as descriptor_file:
        for _, element in ElementTree.iterparse(descriptor_file):
            if element.tag == "DescriptorRecord":
                descriptor_id = element.findtext("DescriptorUI")
                for term_element in element.iter("Term"):
                    term = term_element.findtext("String").lower()
                    descriptor_ids_by_term[term].add(descriptor_id)
                    entry_terms_by_descriptor_id[descriptor_id].add(term)
                element.clear()
    mesh_descriptor_terms = (dict(descriptor_ids_by_term), dict(entry_terms_by_descriptor_id))
    os.makedirs(config.CACHE_DIR, exist_ok=True)
    with open(cache_path, "wb") as cache_file:
        pickle.dump(mesh_descriptor_terms, cache_file)
    return mesh_descriptor_terms


def _build_disease_ontology_lookups(disease_ontology_graph):
    """(doids_by_name, doids_by_exact_synonym, doids_by_mesh_id, doid_names) of the non-obsolete DOID terms."""
    doids_by_name, doids_by_exact_synonym, doids_by_mesh_id, doid_names = (defaultdict(set), defaultdict(set),
                                                                           defaultdict(set), {})
    for doid, term_attributes in disease_ontology_graph.nodes(data=True):
        if not doid.startswith("DOID:"):
            continue
        doid_names[doid] = term_attributes.get("name", "").lower()
        doids_by_name[doid_names[doid]].add(doid)
        for synonym_line in term_attributes.get("synonym", []):
            synonym_match = re.match(r'"(.*)" EXACT', synonym_line)
            if synonym_match:
                doids_by_exact_synonym[synonym_match.group(1).lower()].add(doid)
        for cross_reference in term_attributes.get("xref", []):
            if cross_reference.startswith("MESH:"):
                doids_by_mesh_id[cross_reference[len("MESH:"):]].add(doid)
    return doids_by_name, doids_by_exact_synonym, doids_by_mesh_id, doid_names


def _choose_one_doid(candidate_doids, preferred_names, doid_names, is_a_graph):
    """One DOID of several candidates: the one named like one of preferred_names, else the one that is an is_a ancestor
    of most of the other candidates, else the lowest id."""
    named_candidates = sorted(doid for doid in candidate_doids if doid_names.get(doid) in preferred_names)
    if named_candidates:
        return named_candidates[0]

    def count_descendant_candidates(doid):
        ancestors_by_candidate = {other_doid: (nx.descendants(is_a_graph, other_doid) if other_doid in is_a_graph
                                               else set()) for other_doid in candidate_doids}
        return sum(doid in ancestors for other_doid, ancestors in ancestors_by_candidate.items() if other_doid != doid)
    return sorted(candidate_doids, key=lambda doid: (-count_descendant_candidates(doid), doid))[0]


def map_mesh_disease_names_to_doids(disease_names, disease_ontology_graph):
    """(disease_doids, doid_mapping_rules): one DOID or None and the rule that gave it, per disease name (rules in the
    module docstring)."""
    descriptor_ids_by_term, entry_terms_by_descriptor_id = _load_mesh_descriptor_terms()
    doids_by_name, doids_by_exact_synonym, doids_by_mesh_id, doid_names = _build_disease_ontology_lookups(
        disease_ontology_graph)
    is_a_graph = nx.DiGraph([(child_doid, parent_doid) for child_doid, parent_doid, relation
                             in disease_ontology_graph.edges(keys=True) if relation == "is_a"])
    curated_table = pd.read_csv(CURATED_DISEASE_DOID_TABLE_PATH)
    curated_doid_by_name = {str(curated_name).lower(): curated_doid for curated_name, curated_doid
                            in zip(curated_table["disease_name"], curated_table["doid"])
                            if isinstance(curated_doid, str) and curated_doid.startswith("DOID:")}
    disease_doids, doid_mapping_rules = [], []
    for disease_name in disease_names:
        name_key = disease_name.strip().lower()
        descriptor_ids = descriptor_ids_by_term.get(name_key, set())
        entry_terms = set().union(*[entry_terms_by_descriptor_id[descriptor_id] for descriptor_id in descriptor_ids]) \
            if descriptor_ids else set()
        mesh_candidate_doids = set().union(*[doids_by_mesh_id.get(descriptor_id, set())
                                             for descriptor_id in descriptor_ids]) if descriptor_ids else set()
        entry_term_candidate_doids = set().union(*[doids_by_name.get(term, set()) | doids_by_exact_synonym.get(term, set())
                                                   for term in entry_terms]) if entry_terms else set()
        if name_key in doids_by_name:
            rule, candidate_doids = "do_name", doids_by_name[name_key]
        elif name_key in doids_by_exact_synonym:
            rule, candidate_doids = "do_exact_synonym", doids_by_exact_synonym[name_key]
        elif mesh_candidate_doids:
            rule, candidate_doids = "mesh_xref", mesh_candidate_doids
        elif entry_term_candidate_doids:
            rule, candidate_doids = "mesh_entry_term", entry_term_candidate_doids
        elif name_key in curated_doid_by_name:
            rule, candidate_doids = "curated_table", {curated_doid_by_name[name_key]}
        else:
            rule, candidate_doids = "unmapped", set()
        disease_doids.append(_choose_one_doid(candidate_doids, {name_key} | entry_terms, doid_names, is_a_graph)
                             if candidate_doids else None)
        doid_mapping_rules.append(rule)
    return disease_doids, doid_mapping_rules
