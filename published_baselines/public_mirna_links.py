"""miRNA layer of the four MeSH-named published datasets (they ship no miRNAs), built from the public sources and with
the name matching of our v2026 update of Fu and Zhou (old repo build_updated_datasets.py).

miRNA nodes   (MIRNA_NODE_SOURCE) "public_databases" (default, since 2026-12-16): every miRNA family of the two
              databases below, kept in a dataset when it has at least one link to its lncRNAs or diseases, as the Fu and
              Zhou benchmarks hold the miRNAs their databases (starBase v2.0, HMDD v2.0 / v3.0) link to their lncRNAs or
              diseases (Fu: 495 miRNAs, only 232 of them linked on both sides). "our_fu_and_zhou_mirnas" (the first
              version): only the union of the miRNAs of our Fu (dataset1_v2026, 495) and Zhou (dataset2_v2026, 295)
              datasets, 513 families. Family level, Fu's convention ("mir181b", "let7f"; hsa-mir-181b-2 and
              hsa-miR-181b-5p -> "mir181b"); names that are not miRNA names are left out.
lncRNA-miRNA  ENCORI hg38 miRNA-lncRNA (successor of starBase v2.0), geneType lncRNA, clipExpNum >= 1, as the v2026
              update. lncRNA names on both sides go through the HGNC canonical symbol (current symbol / unique previous
              symbol / unique alias, else the upper-cased name); a mature ENCORI name (hsa-miR-181b-5p) -> its family.
miRNA-disease HMDD v4.0 (HMDD/alldata_v4_doid.csv): a record links its miRNA family to every dataset disease whose DOID
              (paper_datasets mapping) equals the record's DOID, or whose name equals the record's disease name
              (case-insensitive). No propagation to ancestor diseases: the four datasets hold direct annotations (as
              Zhou, where the v2026 update did not propagate either).
Similarities  mirna_functional_similarity: PBPA of the miRNA-disease rows with the dataset's disease semantic similarity
              (similarities.compute_pbpa_similarity, the loop of data_preprocessing.ipynb); mirna_gip_similarity:
              Gaussian interaction profile kernel of those rows, diagonal 0 (as the notebook's getGauSiNet).
"""
import os
import pickle
import re
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

import config
import paper_datasets
import similarities

ENCORI_LNCRNA_MIRNA_PATH = f"{paper_datasets.CURATION_DATASET_DIR}/encori/lncRNA/hg38_miRlncRNA.txt"
HMDD_DOID_PATH = f"{paper_datasets.CURATION_DATASET_DIR}/HMDD/alldata_v4_doid.csv"
HGNC_PATH = f"{paper_datasets.CURATION_DATASET_DIR}/HGNC/hgnc_complete_set.txt"
OUR_MIRNA_SOURCE_SPLITS = ("dataset1_v2026", "dataset2_v2026")
MIN_CLIP_EXPERIMENT_COUNT = 1
MIRNA_NODE_SOURCE = "public_databases"      # or "our_fu_and_zhou_mirnas" (module docstring)
MIRNA_NAME_PATTERN = re.compile(r"^(?:hsa-)?(mir|let)-?(\d+[a-z]*)(?:-(\d+))?(?:-[35]p)?$", re.I)


@dataclass
class MirnaLayer:
    """mirna_names: family keys; lncrna_mirna_adjacency (n_lncrnas, n_mirnas), mirna_disease_adjacency (n_mirnas,
    n_diseases), 0/1; the two miRNA similarities (n_mirnas, n_mirnas); lncrna_mirna_edges / mirna_disease_edges:
    provenance tables (one row per link); build_report: count lines."""
    mirna_names: list
    lncrna_mirna_adjacency: np.ndarray
    mirna_disease_adjacency: np.ndarray
    mirna_functional_similarity: np.ndarray
    mirna_gip_similarity: np.ndarray
    lncrna_mirna_edges: pd.DataFrame
    mirna_disease_edges: pd.DataFrame
    build_report: list


def compute_mirna_family_key(mirna_name):
    """Family key ("mir181b", "let7f") of a precursor, mature or family name; None when it is not a miRNA name."""
    name_match = MIRNA_NAME_PATTERN.match(str(mirna_name).strip())
    return None if name_match is None else name_match.group(1).lower() + name_match.group(2).lower()


def load_our_mirna_family_keys():
    """Sorted union of the family keys of the miRNAs of OUR_MIRNA_SOURCE_SPLITS."""
    family_keys = set()
    for split_name in OUR_MIRNA_SOURCE_SPLITS:
        mirna_names = pd.read_csv(f"{paper_datasets.OLD_REPO_DATASET_DIR}/{split_name}/interaction/lnc_mi.csv",
                                  index_col="0", nrows=0).columns
        family_keys |= {compute_mirna_family_key(mirna_name) for mirna_name in mirna_names}
    assert None not in family_keys
    return sorted(family_keys)


def load_public_mirna_family_keys(encori_records, hmdd_records):
    """Sorted family keys of every miRNA of the ENCORI CLIP-supported lncRNA pairs and of HMDD v4.0."""
    family_keys = set(encori_records.mirna_family) | set(hmdd_records.mirna_family)
    return sorted(family_key for family_key in family_keys if isinstance(family_key, str))   # unparsed names: None / NaN


def load_hgnc_symbol_canonicalizer():
    """Function name -> HGNC canonical symbol (current / unique previous / unique alias, else the upper-cased name),
    as the old repo's load_hgnc."""
    hgnc_table = pd.read_csv(HGNC_PATH, sep="\t", dtype=str, low_memory=False).fillna("")
    current_symbols, symbols_by_previous_symbol, symbols_by_alias = set(), defaultdict(set), defaultdict(set)
    for hgnc_row in hgnc_table.itertuples(index=False):
        symbol = hgnc_row.symbol.upper()
        current_symbols.add(symbol)
        for previous_symbol in hgnc_row.prev_symbol.strip('"').split("|"):
            if previous_symbol:
                symbols_by_previous_symbol[previous_symbol.upper()].add(symbol)
        for alias_symbol in hgnc_row.alias_symbol.strip('"').split("|"):
            if alias_symbol:
                symbols_by_alias[alias_symbol.upper()].add(symbol)

    def canonicalize_symbol(name):
        name_key = str(name).strip().upper()
        if name_key in current_symbols:
            return name_key
        for symbols_by_name in (symbols_by_previous_symbol, symbols_by_alias):
            if len(symbols_by_name.get(name_key, ())) == 1:
                return next(iter(symbols_by_name[name_key]))
        return name_key
    return canonicalize_symbol


def load_encori_lncrna_mirna_records():
    """DataFrame (lncrna_symbol, mirna_family, clip_experiment_count): the CLIP-supported ENCORI lncRNA-miRNA pairs
    (max clipExpNum over sites), cached in CACHE_DIR (the source file is 380 MB)."""
    cache_path = f"{config.CACHE_DIR}/encori_lncrna_mirna_clip{MIN_CLIP_EXPERIMENT_COUNT}.pkl"
    if os.path.exists(cache_path):
        return pd.read_pickle(cache_path)
    encori_table = pd.read_csv(ENCORI_LNCRNA_MIRNA_PATH, sep="\t",
                               usecols=["miRNAname", "geneName", "geneType", "clipExpNum"])
    encori_table = encori_table[(encori_table.clipExpNum >= MIN_CLIP_EXPERIMENT_COUNT)
                                & (encori_table.geneType == "lncRNA")]
    encori_records = encori_table.groupby(["geneName", "miRNAname"]).clipExpNum.max().reset_index()
    encori_records = pd.DataFrame({"lncrna_symbol": encori_records.geneName,
                                   "mature_mirna": encori_records.miRNAname,
                                   "mirna_family": encori_records.miRNAname.map(compute_mirna_family_key),
                                   "clip_experiment_count": encori_records.clipExpNum})
    os.makedirs(config.CACHE_DIR, exist_ok=True)
    encori_records.to_pickle(cache_path)
    return encori_records


def load_hmdd_records():
    """DataFrame (mirna_family, disease_name, doid, pmid) of HMDD v4.0."""
    hmdd_table = pd.read_csv(HMDD_DOID_PATH, dtype=str)
    return pd.DataFrame({"mirna_family": hmdd_table.miRNA.map(compute_mirna_family_key),
                         "disease_name": hmdd_table.disease.str.strip().str.lower(),
                         "doid": hmdd_table.doid, "pmid": hmdd_table.PMID})


def build_mirna_layer(lncrna_names, disease_names, disease_doids, disease_semantic_similarity, mirna_family_keys,
                      encori_records, hmdd_records, canonicalize_symbol):
    """MirnaLayer of one dataset (module docstring)."""
    lncrna_indices_by_symbol = defaultdict(list)
    for lncrna_index, lncrna_name in enumerate(lncrna_names):
        lncrna_indices_by_symbol[canonicalize_symbol(lncrna_name)].append(lncrna_index)
    disease_indices_by_doid, disease_indices_by_name = defaultdict(list), defaultdict(list)
    for disease_index, (disease_name, disease_doid) in enumerate(zip(disease_names, disease_doids)):
        disease_indices_by_name[disease_name.strip().lower()].append(disease_index)
        if disease_doid is not None:
            disease_indices_by_doid[disease_doid].append(disease_index)
    family_index_by_key = {family_key: family_index for family_index, family_key in enumerate(mirna_family_keys)}

    lncrna_mirna_adjacency = np.zeros((len(lncrna_names), len(mirna_family_keys)), dtype=int)
    clip_counts_by_link = defaultdict(int)
    for encori_row in encori_records.itertuples(index=False):
        family_index = family_index_by_key.get(encori_row.mirna_family)
        if family_index is None:
            continue
        for lncrna_index in lncrna_indices_by_symbol.get(canonicalize_symbol(encori_row.lncrna_symbol), ()):
            lncrna_mirna_adjacency[lncrna_index, family_index] = 1
            clip_counts_by_link[(lncrna_index, family_index)] = max(clip_counts_by_link[(lncrna_index, family_index)],
                                                                    int(encori_row.clip_experiment_count))
    mirna_disease_adjacency = np.zeros((len(mirna_family_keys), len(disease_names)), dtype=int)
    pmids_by_link, match_rules_by_link = defaultdict(set), defaultdict(set)
    for hmdd_row in hmdd_records.itertuples(index=False):
        family_index = family_index_by_key.get(hmdd_row.mirna_family)
        if family_index is None:
            continue
        for match_rule, disease_indices in (("doid", disease_indices_by_doid.get(hmdd_row.doid, ())),
                                            ("name", disease_indices_by_name.get(hmdd_row.disease_name, ()))):
            for disease_index in disease_indices:
                mirna_disease_adjacency[family_index, disease_index] = 1
                pmids_by_link[(family_index, disease_index)].add(str(hmdd_row.pmid))
                match_rules_by_link[(family_index, disease_index)].add(match_rule)

    is_linked_family = (lncrna_mirna_adjacency.sum(0) > 0) | (mirna_disease_adjacency.sum(1) > 0)
    kept_family_indices = np.flatnonzero(is_linked_family)
    kept_mirna_names = [mirna_family_keys[family_index] for family_index in kept_family_indices]
    kept_lncrna_mirna_adjacency = lncrna_mirna_adjacency[:, kept_family_indices]
    kept_mirna_disease_adjacency = mirna_disease_adjacency[kept_family_indices]
    mirna_disease_profiles = kept_mirna_disease_adjacency.astype(float)
    lncrna_mirna_edges = pd.DataFrame(
        [{"lncrna": lncrna_names[lncrna_index], "mirna": mirna_family_keys[family_index],
          "max_clip_experiment_count": clip_count} for (lncrna_index, family_index), clip_count
         in sorted(clip_counts_by_link.items())])
    mirna_disease_edges = pd.DataFrame(
        [{"mirna": mirna_family_keys[family_index], "disease": disease_names[disease_index],
          "doid": disease_doids[disease_index], "matched_by": ";".join(sorted(match_rules_by_link[link])),
          "n_hmdd_pmids": len(pmids_by_link[link])} for link in sorted(pmids_by_link)
         for family_index, disease_index in [link]])
    both_link_mask = (kept_lncrna_mirna_adjacency.sum(0) > 0) & (kept_mirna_disease_adjacency.sum(1) > 0)
    build_report = [
        f"miRNA families available ({MIRNA_NODE_SOURCE}): {len(mirna_family_keys)}; linked in this dataset: "
        f"{len(kept_mirna_names)} (to lncRNAs and diseases both: {int(both_link_mask.sum())})",
        f"lncRNA-miRNA links (ENCORI, clipExpNum >= {MIN_CLIP_EXPERIMENT_COUNT}): {int(kept_lncrna_mirna_adjacency.sum())}"
        f"; lncRNAs with a link: {int((kept_lncrna_mirna_adjacency.sum(1) > 0).sum())}/{len(lncrna_names)}",
        f"miRNA-disease links (HMDD v4.0): {int(kept_mirna_disease_adjacency.sum())}; diseases with a link: "
        f"{int((kept_mirna_disease_adjacency.sum(0) > 0).sum())}/{len(disease_names)}"]
    return MirnaLayer(
        mirna_names=kept_mirna_names,
        lncrna_mirna_adjacency=kept_lncrna_mirna_adjacency.astype(float),
        mirna_disease_adjacency=kept_mirna_disease_adjacency.astype(float),
        mirna_functional_similarity=similarities.compute_pbpa_similarity(disease_semantic_similarity,
                                                                          mirna_disease_profiles),
        mirna_gip_similarity=similarities.compute_lncrna_disease_gip_similarities(mirna_disease_profiles)[0],
        lncrna_mirna_edges=lncrna_mirna_edges, mirna_disease_edges=mirna_disease_edges, build_report=build_report)


def count_public_families_outside_ours(lncrna_names, disease_names, disease_doids, mirna_family_keys, encori_records,
                                       hmdd_records, canonicalize_symbol):
    """Number of miRNA families of ENCORI / HMDD outside mirna_family_keys that would link to a lncRNA AND a disease of
    the dataset (what a miRNA set taken from the public sources instead of ours would add)."""
    lncrna_symbols = {canonicalize_symbol(lncrna_name) for lncrna_name in lncrna_names}
    disease_name_keys = {disease_name.strip().lower() for disease_name in disease_names}
    dataset_doids = {disease_doid for disease_doid in disease_doids if disease_doid is not None}
    lncrna_linked_families = {encori_row.mirna_family for encori_row in encori_records.itertuples(index=False)
                              if canonicalize_symbol(encori_row.lncrna_symbol) in lncrna_symbols}
    disease_linked_families = set(hmdd_records.mirna_family[hmdd_records.doid.isin(dataset_doids)
                                                            | hmdd_records.disease_name.isin(disease_name_keys)])
    return len((lncrna_linked_families & disease_linked_families) - set(mirna_family_keys) - {None})
