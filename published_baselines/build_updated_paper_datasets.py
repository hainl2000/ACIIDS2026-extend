"""Updated versions of the four MeSH-named published datasets: the same lncRNAs, diseases and miRNA layer, with the
lncRNA-disease associations refreshed from the newer release of the database each dataset was built from, as our
v2026 update of Fu and Zhou (old repo build_updated_datasets.py): new matrix = the published associations OR the
associations of the newer release, restricted to the dataset's own lncRNAs and diseases.

    dataset                  built from (as published)                   newer release used
    lncrnadisease_benchmark  LncRNADisease (Peng et al. preprocessing)   LncRNADisease v3.0
    mndr_benchmark           MNDR v2.0                                   RNADisease v4.0 (the successor of MNDR v3.0)
    hgcmlda_dataset1         LncRNADisease v2.0 + Lnc2Cancer v3.0        LncRNADisease v3.0 (Lnc2Cancer left out: our copy
                                                                         is release 3.0, the one the dataset was built from,
                                                                         as for Zhou in the v2026 update)
    hgcmlda_dataset2         MNDR v3.0                                   RNADisease v4.0

Records, human only: LncRNADisease v3.0 with the filter of the v2026 update (category lncRNA, a validation method that
is not one of PREDICTION_TOOL_NAMES); the experiment file of RNADisease v4.0 (RNA type lncRNA). Lnc2Cancer 3.0 (every
record) can be read but no dataset uses it (SOURCE_NAMES_BY_DATASET).
Matching: lncRNA names on both sides through the HGNC canonical symbol (public_mirna_links.load_hgnc_symbol_canonicalizer,
as the v2026 update). A record and a dataset disease match by either rule:
  mesh  the record's disease name (a MeSH 2026 heading or entry term) or, for RNADisease, its MeSH ID gives the
        descriptor of the dataset disease (a MeSH heading);
  doid  the record's DOID (RNADisease: its DO ID; the others: the curated name -> DOID table the v2026 update used,
        paper_datasets.CURATED_DISEASE_DOID_TABLE_PATH) is the DOID of the dataset disease, and of no other disease of
        the dataset (paper_datasets mapping).
No propagation to ancestor diseases: the four datasets hold direct annotations.
High-throughput records: a record is "bulk" when its publication reports more than BULK_PUBLICATION_LNCRNA_COUNT
lncRNAs for the same disease in the same database (an expression profile rather than a targeted study). They are left
out (MAX_PUBLICATION_LNCRNAS, the user's choice of 2026-12-29: one profiling paper would otherwise add 325 links to
Periodontitis in hgcmlda_dataset2); --keep-every-record keeps them, and the report counts what they add.

Input: the published folders data/paper_datasets/<dataset>/ written by build_paper_dataset_splits.py (the labels the
reported runs use, with their miRNA layer). Output under data/paper_datasets/, the published folders untouched:
  <dataset>_v2026/       a copy of <dataset>/ (same basic/, miRNA layer, similarities and miRNA provenance) with
                         interaction/lnc_di.csv updated, plus provenance/lnc_di_edges.csv (lncrna_name, disease_name,
                         in_old, in_new, sources, matching_rules, n_pubmed_ids, is_bulk_only) and the update report
                         appended to build_report.txt
  <dataset>_v2026_leaf/  the same with its leaf split in index/, as <dataset>_leaf/ (no true-path completion: direct
                         annotations)

    python published_baselines/build_updated_paper_datasets.py [dataset ...] [--report-only] [--keep-every-record]
        --report-only         print the update report of each dataset without writing any folder
        --keep-every-record   keep the bulk records too (default: leave out the records of publications reporting more
                              than MAX_PUBLICATION_LNCRNAS lncRNAs for one disease in one database)
"""
import functools
import os
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_paper_dataset_splits  # noqa: E402  (puts the repository root on sys.path and makes it the directory)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import disease_ontology  # noqa: E402
import leaf_splits  # noqa: E402
import paper_datasets  # noqa: E402
import public_mirna_links  # noqa: E402

UPDATED_DATASET_SUFFIX = "_v2026"
LNCRNADISEASE_PATH = f"{paper_datasets.CURATION_DATASET_DIR}/lncRNADiseaseDatabase/lncRNA.csv"
LNC2CANCER_PATH = f"{paper_datasets.CURATION_DATASET_DIR}/lnc2Cancer3/lncRNA.csv"
RNADISEASE_PATH = f"{paper_datasets.CURATION_DATASET_DIR}/RNADisease/RNADiseasev4.0_RNA-disease_experiment_lncRNA.csv"
# LncRNADisease records whose method field names a prediction tool (the v2026 update's PREDICTION_TOOLS)
PREDICTION_TOOL_NAMES = {"TAM", "LDAP", "LRLSLDA-LNCSIM1", "LRLSLDA-LNCSIM2", "RWRLNCD"}
SOURCE_NAMES_BY_DATASET = {
    "lncrnadisease_benchmark": ("LncRNADisease v3.0",),
    "mndr_benchmark": ("RNADisease v4.0",),
    "hgcmlda_dataset1": ("LncRNADisease v3.0",),       # Lnc2Cancer 3.0 is the release it was built from
    "hgcmlda_dataset2": ("RNADisease v4.0",),
}
N_REPORTED_UNMAPPED_DISEASE_NAMES = 10
BULK_PUBLICATION_LNCRNA_COUNT = 20     # more lncRNAs than this for one disease in one publication: a "bulk" record
MAX_PUBLICATION_LNCRNAS = BULK_PUBLICATION_LNCRNA_COUNT    # records of larger publications are left out by default
N_REPORTED_PUBLICATIONS = 5


@functools.lru_cache(maxsize=1)
def load_curated_doid_by_disease_name():
    """{lower-cased disease name: DOID} of the curated table the v2026 update used."""
    curated_table = pd.read_csv(paper_datasets.CURATED_DISEASE_DOID_TABLE_PATH, dtype=str)
    return dict(zip(curated_table["disease_name"].str.strip().str.lower(), curated_table["doid"].str.strip()))


def map_disease_names_to_curated_doids(disease_names):
    """Series of the curated DOID of each disease name (None when the table has none)."""
    curated_doids = disease_names.str.strip().str.lower().map(load_curated_doid_by_disease_name())
    return curated_doids.astype(object).where(curated_doids.notna(), None)


def load_lncrnadisease_records():
    """(n_records, 6) DataFrame (lncrna_name, disease_name, mesh_descriptor_id = None, doid, pubmed_id, source) of the
    experimental human records of LncRNADisease v3.0, filtered as the v2026 update (doid: curated table)."""
    record_table = pd.read_csv(LNCRNADISEASE_PATH, encoding="utf-8-sig", dtype=str)
    record_table.columns = [column.strip() for column in record_table.columns]
    method_names = record_table["Validated Method//Prediction Method"].fillna("").str.strip()
    is_kept = ((record_table["Species"].str.strip().str.lower() == "homo sapiens") &
               (record_table["ncRNA Category"].str.strip().str.lower() == "lncrna") &
               method_names.ne("") & ~method_names.str.upper().isin(PREDICTION_TOOL_NAMES))
    disease_names = record_table.loc[is_kept, "Disease Name"].fillna("").str.strip()
    return pd.DataFrame({"lncrna_name": record_table.loc[is_kept, "ncRNA Symbol"].str.strip(),
                         "disease_name": disease_names, "mesh_descriptor_id": None,
                         "doid": map_disease_names_to_curated_doids(disease_names),
                         "pubmed_id": record_table.loc[is_kept, "PubMed ID"], "source": "LncRNADisease v3.0"})


def load_lnc2cancer_records():
    """(n_records, 6) DataFrame of every Lnc2Cancer 3.0 record (human by design), columns as
    load_lncrnadisease_records (doid: curated table)."""
    record_table = pd.read_csv(LNC2CANCER_PATH, encoding="utf-8-sig", dtype=str)
    disease_names = record_table["cancer type"].fillna("").str.strip()
    return pd.DataFrame({"lncrna_name": record_table["name"].str.strip(), "disease_name": disease_names,
                         "mesh_descriptor_id": None, "doid": map_disease_names_to_curated_doids(disease_names),
                         "pubmed_id": record_table["pubmed id"], "source": "Lnc2Cancer 3.0"})


def load_rnadisease_records():
    """(n_records, 6) DataFrame of the human lncRNA records of the RNADisease v4.0 experiment file, columns as
    load_lncrnadisease_records (mesh_descriptor_id and doid: the record's MeSH ID and DO ID, None when missing)."""
    record_table = pd.read_csv(RNADISEASE_PATH, dtype=str)
    is_kept = (record_table["specise"] == "Homo sapiens") & (record_table["RNA Type"] == "lncRNA")
    mesh_descriptor_ids = record_table.loc[is_kept, "MeSH ID"].fillna("").str.strip()
    doids = record_table.loc[is_kept, "DO ID"].fillna("").str.strip()
    return pd.DataFrame({"lncrna_name": record_table.loc[is_kept, "RNA Symbol"].str.strip(),
                         "disease_name": record_table.loc[is_kept, "Disease Name"].fillna("").str.strip(),
                         "mesh_descriptor_id": mesh_descriptor_ids.where(mesh_descriptor_ids.ne(""), None),
                         "doid": doids.where(doids.ne(""), None),
                         "pubmed_id": record_table.loc[is_kept, "PMID"], "source": "RNADisease v4.0"})


def count_publication_lncrnas(records):
    """(n_records,) int array: the number of distinct lncRNAs the record's publication reports for its disease in its
    database (1 for a record without a PubMed id)."""
    publication_keys = records[["source", "pubmed_id", "disease_name"]].fillna("").astype(str).agg("|".join, axis=1)
    lncrna_counts = records.groupby(publication_keys)["lncrna_name"].transform("nunique").to_numpy()
    has_pubmed_id = records["pubmed_id"].fillna("").astype(str).str.strip().ne("").to_numpy()
    return np.where(has_pubmed_id, lncrna_counts, 1)


RECORD_LOADER_BY_SOURCE = {"LncRNADisease v3.0": load_lncrnadisease_records,
                           "Lnc2Cancer 3.0": load_lnc2cancer_records, "RNADisease v4.0": load_rnadisease_records}


@dataclass
class PublishedDatasetFolder:
    """The arrays of a published folder data/paper_datasets/<dataset>/. lncrna_disease_adjacency: (n_lncrnas,
    n_diseases) 0/1; lncrna_mirna_adjacency: (n_lncrnas, n_mirnas); mirna_disease_adjacency: (n_mirnas, n_diseases);
    disease_semantic_similarity: (n_diseases, n_diseases); disease_doids: one DOID or None per disease."""
    dataset_name: str
    lncrna_names: list
    disease_names: list
    disease_doids: list
    lncrna_disease_adjacency: np.ndarray
    lncrna_mirna_adjacency: np.ndarray
    mirna_disease_adjacency: np.ndarray
    disease_semantic_similarity: np.ndarray


def load_published_dataset_folder(dataset_name):
    """PublishedDatasetFolder of data/paper_datasets/<dataset_name>/."""
    dataset_dir = f"{paper_datasets.PAPER_DATASET_DIR}/{dataset_name}"
    lncrna_disease_frame = pd.read_csv(f"{dataset_dir}/interaction/lnc_di.csv", index_col="0")
    disease_table = pd.read_csv(f"{dataset_dir}/basic/disease.csv")
    assert list(disease_table["name"]) == list(lncrna_disease_frame.columns)
    return PublishedDatasetFolder(
        dataset_name=dataset_name, lncrna_names=list(lncrna_disease_frame.index),
        disease_names=list(lncrna_disease_frame.columns),
        disease_doids=[disease_doid if isinstance(disease_doid, str) else None for disease_doid in disease_table["doid"]],
        lncrna_disease_adjacency=lncrna_disease_frame.to_numpy(dtype=float),
        lncrna_mirna_adjacency=pd.read_csv(f"{dataset_dir}/interaction/lnc_mi.csv", index_col="0").to_numpy(dtype=float),
        mirna_disease_adjacency=pd.read_csv(f"{dataset_dir}/interaction/mi_di.csv", index_col="0").to_numpy(dtype=float),
        disease_semantic_similarity=np.load(f"{dataset_dir}/multi_similarities/di_semantic_similarity.npy"))


@dataclass
class LinkUpdate:
    """updated_lncrna_disease_adjacency: (n_lncrnas, n_diseases) 0/1, the published associations OR those of the
    newer release; edges: one row per association of the result (lncrna_name, disease_name, in_old, in_new, sources,
    matching_rules, n_pubmed_ids, is_bulk_only); report_lines: the update report."""
    updated_lncrna_disease_adjacency: np.ndarray
    edges: pd.DataFrame
    report_lines: list


def resolve_record_descriptor_ids(disease_name, mesh_descriptor_id, descriptor_ids_by_term):
    """MeSH descriptor ids of a record's disease: its own MeSH ID when it has one, else those of its name (a MeSH
    heading or entry term, case-insensitive)."""
    if isinstance(mesh_descriptor_id, str) and mesh_descriptor_id:
        return {mesh_descriptor_id}
    return descriptor_ids_by_term.get(str(disease_name).strip().lower(), set())


def build_dataset_disease_lookups(published_folder, descriptor_ids_by_term):
    """(disease_indices_by_descriptor_id, disease_index_by_unique_doid, diseases_without_descriptor): the dataset
    diseases of each MeSH descriptor, the one dataset disease of each DOID held by a single disease, and the diseases
    whose name gives no descriptor."""
    disease_indices_by_descriptor_id, diseases_without_descriptor = defaultdict(list), []
    for disease_index, disease_name in enumerate(published_folder.disease_names):
        disease_descriptor_ids = descriptor_ids_by_term.get(str(disease_name).strip().lower(), set())
        if not disease_descriptor_ids:
            diseases_without_descriptor.append(disease_name)
        for descriptor_id in disease_descriptor_ids:
            disease_indices_by_descriptor_id[descriptor_id].append(disease_index)
    doid_counts = Counter(disease_doid for disease_doid in published_folder.disease_doids if disease_doid)
    disease_index_by_unique_doid = {disease_doid: disease_index
                                    for disease_index, disease_doid in enumerate(published_folder.disease_doids)
                                    if disease_doid and doid_counts[disease_doid] == 1}
    return disease_indices_by_descriptor_id, disease_index_by_unique_doid, diseases_without_descriptor


def build_link_update(published_folder, records, canonicalize_symbol, descriptor_ids_by_term,
                      max_publication_lncrnas=None):
    """LinkUpdate of a MeSH-named PublishedDatasetFolder with the records (DataFrame of the RECORD_LOADER_BY_SOURCE
    loaders): every record whose lncRNA and disease are in the dataset (module docstring) sets its cell to 1. With
    max_publication_lncrnas, the records of publications above it are left out."""
    published_adjacency = (np.asarray(published_folder.lncrna_disease_adjacency) > 0).astype(np.int8)
    lncrna_indices_by_symbol = defaultdict(list)
    for lncrna_index, lncrna_name in enumerate(published_folder.lncrna_names):
        lncrna_indices_by_symbol[canonicalize_symbol(lncrna_name)].append(lncrna_index)
    disease_indices_by_descriptor_id, disease_index_by_unique_doid, diseases_without_descriptor = \
        build_dataset_disease_lookups(published_folder, descriptor_ids_by_term)
    publication_lncrna_counts = count_publication_lncrnas(records)
    n_records_left_out = 0
    if max_publication_lncrnas is not None:
        is_kept = publication_lncrna_counts <= max_publication_lncrnas
        n_records_left_out = int((~is_kept).sum())
        records, publication_lncrna_counts = records[is_kept], publication_lncrna_counts[is_kept]
    new_adjacency = np.zeros_like(published_adjacency)
    sources_by_cell, rules_by_cell, pubmed_ids_by_cell = defaultdict(set), defaultdict(set), defaultdict(set)
    targeted_cells, added_cells_by_publication = set(), Counter()
    unmapped_disease_name_counts = Counter()
    n_records_with_dataset_lncrna, n_matched_records, n_records_on_several_diseases = 0, 0, 0
    for record, publication_lncrna_count in zip(records.itertuples(index=False), publication_lncrna_counts):
        lncrna_indices = lncrna_indices_by_symbol.get(canonicalize_symbol(record.lncrna_name), [])
        if not lncrna_indices:
            continue
        n_records_with_dataset_lncrna += 1
        record_descriptor_ids = resolve_record_descriptor_ids(record.disease_name, record.mesh_descriptor_id,
                                                              descriptor_ids_by_term)
        rule_by_disease_index = {disease_index: "mesh" for descriptor_id in record_descriptor_ids
                                 for disease_index in disease_indices_by_descriptor_id.get(descriptor_id, ())}
        doid_disease_index = disease_index_by_unique_doid.get(record.doid) if isinstance(record.doid, str) else None
        if doid_disease_index is not None and doid_disease_index not in rule_by_disease_index:
            rule_by_disease_index[doid_disease_index] = "doid"
        if not rule_by_disease_index:
            if not record_descriptor_ids and not isinstance(record.doid, str):
                unmapped_disease_name_counts[record.disease_name] += 1
            continue
        n_matched_records += 1
        n_records_on_several_diseases += len(rule_by_disease_index) > 1
        for lncrna_index in lncrna_indices:
            for disease_index, rule_name in rule_by_disease_index.items():
                cell = (lncrna_index, disease_index)
                new_adjacency[cell] = 1
                sources_by_cell[cell].add(record.source)
                rules_by_cell[cell].add(rule_name)
                if publication_lncrna_count <= BULK_PUBLICATION_LNCRNA_COUNT:
                    targeted_cells.add(cell)
                if isinstance(record.pubmed_id, str) and record.pubmed_id.strip():
                    pubmed_ids_by_cell[cell].add(record.pubmed_id.strip())
                    if not published_adjacency[cell]:
                        added_cells_by_publication[(record.source, record.pubmed_id.strip(), record.disease_name)] += 1
    updated_adjacency = np.maximum(published_adjacency, new_adjacency)
    lncrna_indices, disease_indices = np.nonzero(updated_adjacency)
    cells = list(zip(lncrna_indices, disease_indices))
    edges = pd.DataFrame({
        "lncrna_name": [published_folder.lncrna_names[index] for index in lncrna_indices],
        "disease_name": [published_folder.disease_names[index] for index in disease_indices],
        "in_old": published_adjacency[lncrna_indices, disease_indices],
        "in_new": new_adjacency[lncrna_indices, disease_indices],
        "sources": [";".join(sorted(sources_by_cell.get(cell, ()))) for cell in cells],
        "matching_rules": [";".join(sorted(rules_by_cell.get(cell, ()))) for cell in cells],
        "n_pubmed_ids": [len(pubmed_ids_by_cell.get(cell, ())) for cell in cells],
        "is_bulk_only": [int(bool(new_adjacency[cell]) and cell not in targeted_cells) for cell in cells]})
    record_counts = {"n_records": len(records) + n_records_left_out, "n_records_left_out": n_records_left_out,
                     "n_records_with_dataset_lncrna": n_records_with_dataset_lncrna,
                     "n_matched_records": n_matched_records,
                     "n_records_on_several_diseases": n_records_on_several_diseases}
    report_lines = build_update_report(published_folder, published_adjacency, new_adjacency, edges, record_counts,
                                       added_cells_by_publication, unmapped_disease_name_counts,
                                       diseases_without_descriptor, max_publication_lncrnas)
    return LinkUpdate(updated_adjacency.astype(int), edges, report_lines)


def build_update_report(published_folder, published_adjacency, new_adjacency, edges, record_counts,
                        added_cells_by_publication, unmapped_disease_name_counts, diseases_without_descriptor,
                        max_publication_lncrnas):
    """Lines of the update report: sizes, the share of the published associations found again in the newer release
    (a check of the matching), what is added by source, matching rule and kind of record, and where it lands."""
    n_lncrnas, n_diseases = published_adjacency.shape
    n_published, n_found = int(published_adjacency.sum()), int(new_adjacency.sum())
    n_found_published = int((published_adjacency & new_adjacency).sum())
    added_adjacency = new_adjacency & (1 - published_adjacency)
    n_added = int(added_adjacency.sum())
    added_edges = edges[(edges.in_old == 0) & (edges.in_new == 1)]
    found_published_edges = edges[(edges.in_old == 1) & (edges.in_new == 1)]
    added_by_lncrna, added_by_disease = added_adjacency.sum(axis=1), added_adjacency.sum(axis=0)
    source_names = SOURCE_NAMES_BY_DATASET[published_folder.dataset_name]
    record_filter_text = ("every record" if max_publication_lncrnas is None else
                          f"records of publications with at most {max_publication_lncrnas} lncRNAs for the disease "
                          f"({record_counts['n_records_left_out']} left out)")
    largest_lncrna_gains = ", ".join(f"{published_folder.lncrna_names[index]} +{added_by_lncrna[index]}"
                                     for index in np.argsort(-added_by_lncrna)[:5])
    largest_disease_gains = ", ".join(f"{published_folder.disease_names[index]} +{added_by_disease[index]}"
                                      for index in np.argsort(-added_by_disease)[:5])
    largest_publications = ", ".join(f"PMID {pubmed_id} ({disease_name}) +{count}" for (_, pubmed_id, disease_name), count
                                     in added_cells_by_publication.most_common(N_REPORTED_PUBLICATIONS))
    return [
        f"{published_folder.dataset_name} -> {published_folder.dataset_name}{UPDATED_DATASET_SUFFIX} (entities "
        f"unchanged: {n_lncrnas} lncRNAs, {n_diseases} diseases); newer release: {', '.join(source_names)}; "
        f"{record_filter_text}",
        f"  records {record_counts['n_records']}, with a dataset lncRNA {record_counts['n_records_with_dataset_lncrna']}, "
        f"matched to a dataset disease {record_counts['n_matched_records']} (on more than one dataset disease: "
        f"{record_counts['n_records_on_several_diseases']})",
        f"  lncRNA-disease published {n_published} | found in the newer release {n_found} (of which "
        f"{n_found_published} published: {n_found_published / max(n_published, 1):.0%} of the published ones found "
        f"again) | added {n_added} | total {n_published + n_added} | density "
        f"{n_published / (n_lncrnas * n_diseases):.2%} -> {(n_published + n_added) / (n_lncrnas * n_diseases):.2%}",
        "  added by source: " + ", ".join(f"{source_name} {int(added_edges.sources.str.contains(source_name, regex=False).sum())}"
                                          for source_name in source_names),
        f"  added by matching rule: mesh {int((added_edges.matching_rules == 'mesh').sum())}, doid only "
        f"{int((added_edges.matching_rules == 'doid').sum())}, both {int((added_edges.matching_rules == 'doid;mesh').sum())}",
        f"  bulk records (publications with more than {BULK_PUBLICATION_LNCRNA_COUNT} lncRNAs for one disease): added "
        f"links supported only by them {int(added_edges.is_bulk_only.sum())} of {n_added}; published links found again "
        f"only through them {int(found_published_edges.is_bulk_only.sum())} of {n_found_published}",
        f"  largest additions by publication: {largest_publications}",
        f"  added per lncRNA: lncRNAs gaining a link {int((added_by_lncrna > 0).sum())}/{n_lncrnas}, largest "
        f"{largest_lncrna_gains}",
        f"  added per disease: diseases gaining a link {int((added_by_disease > 0).sum())}/{n_diseases}, largest "
        f"{largest_disease_gains}",
        f"  dataset diseases without a MeSH descriptor (only the doid rule can add to them): "
        f"{len(diseases_without_descriptor)}",
        f"  records of a dataset lncRNA whose disease gives neither a MeSH descriptor nor a DOID: "
        f"{sum(unmapped_disease_name_counts.values())} (most frequent: "
        + ", ".join(f"{name} {count}" for name, count in
                    unmapped_disease_name_counts.most_common(N_REPORTED_UNMAPPED_DISEASE_NAMES)) + ")"]


def write_lncrna_disease_csv(lncrna_disease_adjacency, lncrna_names, disease_names, path):
    """A 0/1 (n_lncrnas, n_diseases) matrix in the format of the interaction/ files (index column "0"), as
    build_paper_dataset_splits writes them."""
    pd.DataFrame(np.asarray(lncrna_disease_adjacency).astype(int), index=pd.Index(lncrna_names, name="0"),
                 columns=disease_names).to_csv(path)


def write_updated_dataset(published_folder, link_update, disease_ontology_graph):
    """Write <dataset>_v2026/ (a copy of the published folder with the updated lnc_di.csv) and <dataset>_v2026_leaf/
    (the same with the leaf split of the updated labels); returns the summary line of the leaf split."""
    updated_dataset_name = f"{published_folder.dataset_name}{UPDATED_DATASET_SUFFIX}"
    published_dir = f"{paper_datasets.PAPER_DATASET_DIR}/{published_folder.dataset_name}"
    dataset_dir = f"{paper_datasets.PAPER_DATASET_DIR}/{updated_dataset_name}"
    leaf_dataset_dir = f"{dataset_dir}_leaf"
    assert updated_dataset_name.endswith(UPDATED_DATASET_SUFFIX), "never overwrite a published folder"
    updated_adjacency = link_update.updated_lncrna_disease_adjacency
    disease_ancestor_matrix = leaf_splits.build_disease_ancestor_matrix_from_doids(published_folder.disease_doids,
                                                                                     disease_ontology_graph)
    leaf_split = leaf_splits.build_leaf_split(
        updated_adjacency, disease_ancestor_matrix, published_folder.lncrna_mirna_adjacency,
        published_folder.mirna_disease_adjacency, published_folder.disease_semantic_similarity,
        is_closed_under_ontology=False)
    assert np.array_equal(leaf_split.completed_lncrna_disease_adjacency, updated_adjacency), "direct annotations"
    leaf_split.split_report = {"source": updated_dataset_name, "split": "leaf (P2x, no DO closure)",
                               **leaf_split.split_report}
    for output_dir in (dataset_dir, leaf_dataset_dir):
        shutil.rmtree(output_dir, ignore_errors=True)
        shutil.copytree(published_dir, output_dir)
        write_lncrna_disease_csv(updated_adjacency, published_folder.lncrna_names, published_folder.disease_names,
                                 f"{output_dir}/interaction/lnc_di.csv")
        link_update.edges.to_csv(f"{output_dir}/provenance/lnc_di_edges.csv", index=False)
        with open(f"{output_dir}/build_report.txt", "a") as report_file:
            report_file.write("\n" + __doc__ + "\n" + "\n".join(link_update.report_lines) + "\n")
    os.makedirs(f"{leaf_dataset_dir}/index")
    leaf_splits.write_leaf_split_index(leaf_split, f"{leaf_dataset_dir}/index")
    test_positive_counts = [fold_report["test_pos"] for fold_report in leaf_split.split_report["folds"]]
    return (f"{updated_dataset_name}: {int(updated_adjacency.sum())} positives, {leaf_split.split_report['leaves']} "
            f"leaves, test positives per fold {test_positive_counts} -> {leaf_dataset_dir}")


def run_updated_paper_datasets(dataset_names, is_report_only, max_publication_lncrnas=None):
    """Build (or, with is_report_only, only report) the update of each dataset name, one after another;
    max_publication_lncrnas as in build_link_update."""
    disease_ontology_graph = disease_ontology.load_disease_ontology_graph()
    canonicalize_symbol = public_mirna_links.load_hgnc_symbol_canonicalizer()
    descriptor_ids_by_term, _ = paper_datasets.load_mesh_descriptor_terms()
    records_by_source = {}
    for dataset_name in dataset_names:
        source_names = SOURCE_NAMES_BY_DATASET[dataset_name]
        for source_name in source_names:
            if source_name not in records_by_source:
                records_by_source[source_name] = RECORD_LOADER_BY_SOURCE[source_name]()
        records = pd.concat([records_by_source[source_name] for source_name in source_names], ignore_index=True)
        published_folder = load_published_dataset_folder(dataset_name)
        link_update = build_link_update(published_folder, records, canonicalize_symbol, descriptor_ids_by_term,
                                        max_publication_lncrnas)
        print("\n".join(link_update.report_lines), flush=True)
        if not is_report_only:
            print(write_updated_dataset(published_folder, link_update, disease_ontology_graph), flush=True)


if __name__ == "__main__":
    chosen_dataset_names = [argument for argument in sys.argv[1:] if not argument.startswith("--")]
    run_updated_paper_datasets(chosen_dataset_names or list(SOURCE_NAMES_BY_DATASET), "--report-only" in sys.argv,
                               None if "--keep-every-record" in sys.argv else MAX_PUBLICATION_LNCRNAS)
