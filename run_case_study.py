"""Case study: rank the lncRNAs not yet linked to a disease, with our model trained on every known link of a split.

    python run_case_study.py [--split dataset2_v2026_leaf] [--diseases DOID:1612 DOID:10534 DOID:9256 DOID:2394]
                             [--seeds 0,1,2,3,4] [--variant <tag of config.VARIANTS_BY_TAG>] [--device cpu|cuda]
                             [--top 30] [--summarize-only]

The default diseases are breast cancer (DOID:1612), stomach cancer (DOID:10534), colorectal cancer (DOID:9256) and
ovarian cancer (DOID:2394), on the Zhou dataset (dataset2_v2026_leaf: its labels as recorded, every known link).

Training, one model per seed for every disease of --diseases at once:
  graph      the full graph: every known link of the split (dataset_files.build_full_graph)
  positives  every known link (index/positive_ij.npy, checked against interaction/lnc_di.csv)
  negatives  as in the cross-validation, one uniform and one degree-matched negative per positive: uniform negatives
             drawn at random among the unknown pairs (seeds.compute_case_study_negative_seed, one draw per seed), and the
             degree-matched negatives of the split (index/negD_ij.npy). A negative whose disease is one of --diseases is
             left out, so no candidate pair was a training negative.
  model      --variant (default config.REFERENCE_VARIANT_TAG, the final model since 2026-12-29: masked GAE node
             embeddings of size 128, 4 chunks per chunking scenario, LDAGM width 64): chunk cross-fitting of the full
             graph, one node-embedding model per graph (cached as cache/node_embeddings/<model>_seed<k>_full_graph_<hash>.npy),
             early stopping on a validation hold-out of the training pairs, then LDAGM refitted on every training pair.
             The seeds are those of fold index CASE_STUDY_FOLD_INDEX with the seed index.
Candidates: for each disease, every lncRNA without a known link to it, scored as a test pair (scores on the full graph,
node embeddings of the chunk-graph mean). Each candidate is flagged:
  is_implied_by_ontology   the lncRNA has a known link to a Disease-Ontology descendant of the disease: by the true-path
                           rule the link follows from the known ones, so it is no new prediction
  is_below_known_disease   the disease is a Disease-Ontology descendant of a known disease of the lncRNA (the link would
                           refine a known one)

Outputs in cache/case_study/<variant>/:
  <split>_seed<k>.npz                    the candidate pairs and logits of every disease, the epoch count, the validation
                                         AUCs of early stopping, the version weights
  <split>_<doid>_candidate_ranking.csv   one row per candidate, ranked by the mean probability over the saved seeds
                                         (sd, mean rank per seed, flags, the lncRNA's known diseases, each seed's
                                         probability); novel_rank ranks the candidates not implied by the ontology
  <split>_summary.md                     per disease: the --top candidates not implied by the ontology, with an empty
                                         evidence column for the check in databases (Lnc2Cancer, LncRNADisease, MNDR)
                                         and the literature (PubMed)
A seed already saved is skipped (it must have the same diseases); --summarize-only only rewrites the rankings from the
saved seeds, so seeds run in separate processes (each with its own --seeds) can be summarised together.

On the server (the node embeddings on the GPU, the pair classifier on the CPU):
    "$CONDA_ENVS_DIR/aciids_project/bin/python" run_case_study.py --device cuda --seeds 0,1,2,3,4
"""
import argparse
import os
import sys

REPOSITORY_ROOT = os.path.dirname(os.path.abspath(__file__))
CASE_STUDY_FOLD_INDEX = 0           # the seeds of the case study's runs are those of this fold index
CASE_STUDY_CACHE_RUN_LABEL = "full_graph"   # in the node-embedding cache names, in place of fold<k>
DEFAULT_SPLIT_NAME = "dataset2_v2026_leaf"
DEFAULT_DISEASE_DOIDS = ("DOID:1612", "DOID:10534", "DOID:9256", "DOID:2394")
DEFAULT_SEEDS = "0,1,2,3,4"
DEFAULT_TOP_COUNT = 30


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default=DEFAULT_SPLIT_NAME, help="split whose known links are the training links")
    parser.add_argument("--diseases", nargs="+", default=list(DEFAULT_DISEASE_DOIDS), help="DOIDs of the diseases")
    parser.add_argument("--seeds", default=DEFAULT_SEEDS, help="comma-separated seed indices to run")
    parser.add_argument("--variant", default="", help="variant tag (default: config.REFERENCE_VARIANT_TAG)")
    parser.add_argument("--device", default="cpu", help="device of the node-embedding models: cpu, cuda or cuda:<k>")
    parser.add_argument("--top", type=int, default=DEFAULT_TOP_COUNT, help="candidates per disease in the summary")
    parser.add_argument("--summarize-only", action="store_true", help="only rewrite the rankings from saved seeds")
    return parser.parse_args()


def build_candidate_set_name(disease_doid):
    """Key of a disease's candidate pairs in pairs_by_set and in the seed files: candidates_doid_<number>."""
    return "candidates_" + disease_doid.replace(":", "_").lower()


def build_case_study_dir(variant_tag):
    return os.path.join(REPOSITORY_ROOT, "cache", "case_study", variant_tag)


def build_training_pairs(split_name, lncrna_disease_adjacency, degree_matched_negative_pairs, case_study_disease_indices,
                         seed_index):
    """(train_pairs (n_train_pairs, 2) node ids, train_labels (n_train_pairs,) 1.0 / 0.0): every known link, as many
    uniform negatives drawn among the unknown pairs, and the split's degree-matched negatives; no negative has a disease
    of case_study_disease_indices."""
    import numpy as np
    import dataset_files
    import seeds
    n_lncrnas = lncrna_disease_adjacency.shape[0]
    positive_pairs = dataset_files.load_positive_pairs(split_name)
    known_link_pairs = np.argwhere(lncrna_disease_adjacency > 0) + [0, n_lncrnas]
    assert sorted(map(tuple, positive_pairs.tolist())) == sorted(map(tuple, known_link_pairs.tolist())), \
        f"{split_name}: index/positive_ij.npy is not the set of known links of interaction/lnc_di.csv"
    unknown_cell_mask = lncrna_disease_adjacency == 0
    unknown_cell_mask[:, case_study_disease_indices] = False
    unknown_pairs = np.argwhere(unknown_cell_mask) + [0, n_lncrnas]
    rng = np.random.default_rng(seeds.compute_case_study_negative_seed(seed_index))
    uniform_negative_pairs = unknown_pairs[rng.choice(len(unknown_pairs), size=len(positive_pairs), replace=False)]
    case_study_disease_node_ids = n_lncrnas + np.asarray(case_study_disease_indices)
    degree_matched_negative_pairs = degree_matched_negative_pairs[
        ~np.isin(degree_matched_negative_pairs[:, 1], case_study_disease_node_ids)]
    assert not lncrna_disease_adjacency[degree_matched_negative_pairs[:, 0],
                                        degree_matched_negative_pairs[:, 1] - n_lncrnas].any()
    train_pairs = np.vstack([positive_pairs, uniform_negative_pairs, degree_matched_negative_pairs])
    train_labels = np.r_[np.ones(len(positive_pairs)),
                         np.zeros(len(uniform_negative_pairs) + len(degree_matched_negative_pairs))]
    return train_pairs, train_labels


def _save_npz_atomically(result_path, arrays_by_key):
    """Write through a partial file, so a stopped run never leaves a truncated result."""
    import numpy as np
    os.makedirs(os.path.dirname(result_path), exist_ok=True)
    partial_path = f"{result_path[:-4]}.{os.getpid()}.partial.npz"
    np.savez(partial_path, **arrays_by_key)
    os.replace(partial_path, result_path)


def run_case_study_seed(variant_tag, split_name, disease_doids, seed_index, result_path):
    """Train the variant on every known link of the split with one seed, score every disease's candidates and save
    them in result_path (see the module docstring)."""
    import time
    import numpy as np
    import config
    import dataset_files
    import run_cross_validation
    variant = config.VARIANTS_BY_TAG[variant_tag]
    assert variant.feature_encoding == "linear", "the case study does not choose periodic encoding settings"
    start_time = time.time()
    split_context = run_cross_validation.build_split_context(split_name)
    full_graph = dataset_files.build_full_graph(split_name)
    lncrna_disease_adjacency = (full_graph.lncrna_disease_adjacency > 0).astype(float)
    n_lncrnas = lncrna_disease_adjacency.shape[0]
    disease_indices = [split_context.disease_names.index(disease_doid) for disease_doid in disease_doids]
    train_pairs, train_labels = build_training_pairs(split_name, lncrna_disease_adjacency,
                                                     split_context.degree_matched_negative_pairs, disease_indices,
                                                     seed_index)
    pairs_by_set, labels_by_set = {"train": train_pairs}, {"train": train_labels}
    candidate_set_names = []
    for disease_doid, disease_index in zip(disease_doids, disease_indices):
        candidate_lncrna_indices = np.flatnonzero(lncrna_disease_adjacency[:, disease_index] == 0)
        candidate_set_name = build_candidate_set_name(disease_doid)
        pairs_by_set[candidate_set_name] = np.column_stack(
            [candidate_lncrna_indices, np.full(len(candidate_lncrna_indices), n_lncrnas + disease_index)])
        labels_by_set[candidate_set_name] = np.zeros(len(candidate_lncrna_indices))
        candidate_set_names.append(candidate_set_name)
    fold_inputs = run_cross_validation.build_graph_inputs(
        variant, full_graph, pairs_by_set, labels_by_set, candidate_set_names, split_context, CASE_STUDY_FOLD_INDEX,
        seed_index, cache_run_label=CASE_STUDY_CACHE_RUN_LABEL)
    n_epochs, early_stopping_validation_aucs = config.TRAINING_EPOCHS, np.zeros(0)
    if variant.early_stopping_patience > 0:
        n_epochs, early_stopping_validation_aucs = run_cross_validation.choose_early_stopping_epoch_count(
            variant, fold_inputs,
            run_cross_validation.build_validation_holdout(fold_inputs, CASE_STUDY_FOLD_INDEX, seed_index), None,
            CASE_STUDY_FOLD_INDEX, seed_index)
    logits_by_set = run_cross_validation.predict_test_logits_by_set(variant, fold_inputs, None, CASE_STUDY_FOLD_INDEX,
                                                                    seed_index, n_epochs)
    seed_result = {"variant_tag": np.array(variant_tag), "split_name": np.array(split_name),
                   "disease_doids": np.array(disease_doids), "n_training_epochs": n_epochs,
                   "early_stopping_validation_auc_by_epoch": early_stopping_validation_aucs,
                   "version_weights": np.array(fold_inputs.cross_fitting_plan.version_weights),
                   "n_train_pairs": len(train_pairs), "n_used_train_pairs": len(fold_inputs.used_train_pairs),
                   "embedding_device": np.array(config.EMBEDDING_DEVICE if variant.use_node_embeddings else "none"),
                   "runtime_seconds": round(time.time() - start_time)}
    for candidate_set_name in candidate_set_names:
        seed_result[f"{candidate_set_name}_pairs"] = pairs_by_set[candidate_set_name]
        seed_result[f"{candidate_set_name}_logits"] = logits_by_set[candidate_set_name]
    _save_npz_atomically(result_path, seed_result)
    validation_text = (f", validation AUC {early_stopping_validation_aucs.max():.4f}"
                       if len(early_stopping_validation_aucs) else "")
    print(f"  [{split_name}] case study seed {seed_index}: {len(train_pairs)} training pairs, {n_epochs} epochs"
          f"{validation_text} | {seed_result['runtime_seconds']}s", flush=True)


def load_seed_results(case_study_dir, split_name, disease_doids):
    """[(seed index, {key: array})] of the saved seeds of the split, sorted by seed; each must have disease_doids."""
    import glob
    import re
    import numpy as np
    seed_result_by_index = {}
    seed_path_pattern = re.compile(rf"{re.escape(split_name)}_seed(?P<seed_index>\d+)\.npz")
    for seed_path in glob.glob(os.path.join(case_study_dir, f"{split_name}_seed*.npz")):
        seed_path_match = seed_path_pattern.fullmatch(os.path.basename(seed_path))
        if not seed_path_match:
            continue
        with np.load(seed_path) as seed_file:
            seed_result = {key: seed_file[key] for key in seed_file.files}
        assert list(seed_result["disease_doids"]) == list(disease_doids), \
            f"{seed_path} has the diseases {list(seed_result['disease_doids'])}, not {list(disease_doids)}"
        seed_result_by_index[int(seed_path_match["seed_index"])] = seed_result
    return [(seed_index, seed_result_by_index[seed_index]) for seed_index in sorted(seed_result_by_index)]


def build_candidate_ranking(seed_results, disease_doid, disease_index, lncrna_disease_adjacency,
                            disease_ancestor_matrix, lncrna_names):
    """DataFrame, one row per candidate lncRNA of the disease, sorted by the mean probability over the seeds."""
    import numpy as np
    import pandas as pd
    candidate_set_name = build_candidate_set_name(disease_doid)
    candidate_pairs = seed_results[0][1][f"{candidate_set_name}_pairs"]
    assert all(np.array_equal(seed_result[f"{candidate_set_name}_pairs"], candidate_pairs)
               for _, seed_result in seed_results)
    probabilities_by_seed = np.stack([1 / (1 + np.exp(-seed_result[f"{candidate_set_name}_logits"]))
                                      for _, seed_result in seed_results])
    ranks_by_seed = (-probabilities_by_seed).argsort(1).argsort(1) + 1
    candidate_lncrna_indices = candidate_pairs[:, 0]
    implied_cell_mask = (lncrna_disease_adjacency @ disease_ancestor_matrix) > 0
    below_known_cell_mask = (lncrna_disease_adjacency @ disease_ancestor_matrix.T) > 0
    candidate_ranking = pd.DataFrame({
        "lncrna_name": [lncrna_names[lncrna_index] for lncrna_index in candidate_lncrna_indices],
        "lncrna_index": candidate_lncrna_indices,
        "mean_probability": probabilities_by_seed.mean(0),
        "probability_sd": probabilities_by_seed.std(0),
        "mean_seed_rank": ranks_by_seed.mean(0),
        "is_implied_by_ontology": implied_cell_mask[candidate_lncrna_indices, disease_index],
        "is_below_known_disease": below_known_cell_mask[candidate_lncrna_indices, disease_index],
        "n_known_diseases": lncrna_disease_adjacency[candidate_lncrna_indices].sum(1).astype(int),
        **{f"probability_seed{seed_index}": probabilities for (seed_index, _), probabilities
           in zip(seed_results, probabilities_by_seed)}})
    candidate_ranking = candidate_ranking.sort_values("mean_probability", ascending=False, kind="stable")
    candidate_ranking.insert(0, "rank", np.arange(1, len(candidate_ranking) + 1))
    novel_ranks = np.cumsum(~candidate_ranking["is_implied_by_ontology"].to_numpy())
    candidate_ranking.insert(1, "novel_rank", np.where(candidate_ranking["is_implied_by_ontology"], 0, novel_ranks))
    return candidate_ranking


def summarize_case_study(variant_tag, split_name, disease_doids, top_count):
    """Write the candidate rankings and the summary of the saved seeds (see the module docstring)."""
    import config
    import dataset_files
    import disease_ontology
    case_study_dir = build_case_study_dir(variant_tag)
    seed_results = load_seed_results(case_study_dir, split_name, disease_doids)
    if not seed_results:
        print(f"no saved seed of {split_name} in {case_study_dir}", flush=True)
        return
    disease_names = dataset_files.load_disease_names(split_name)
    disease_ontology_graph = disease_ontology.load_disease_ontology_graph()
    disease_ancestor_matrix = disease_ontology.build_disease_ancestor_matrix(disease_names, disease_ontology_graph)
    lncrna_disease_adjacency = (dataset_files.load_association_matrices(split_name)[0] > 0).astype(float)
    lncrna_names = dataset_files.load_lncrna_names(split_name)
    seed_indices = [seed_index for seed_index, _ in seed_results]
    epoch_counts = [int(seed_result["n_training_epochs"]) for _, seed_result in seed_results]
    markdown_parts = [f"# Case study on {split_name}: candidate lncRNAs per disease\n",
                      f"Model: {variant_tag} ({config.VARIANTS_BY_TAG[variant_tag].description}), trained on every "
                      f"known link of the split ({int(lncrna_disease_adjacency.sum())} links); no training negative "
                      f"has one of the diseases below. Seeds {', '.join(map(str, seed_indices))}; LDAGM epochs "
                      f"{', '.join(map(str, epoch_counts))} (early stopping). Ranked by the mean probability over the "
                      f"seeds. Candidates implied by the ontology (a known link to a descendant disease) are left out of "
                      f"the tables (novel_rank 0 in the csv). \"below known\": the disease refines a known disease of "
                      f"the lncRNA.\n"]
    for disease_doid in disease_doids:
        disease_index = disease_names.index(disease_doid)
        disease_label = (disease_ontology_graph.nodes[disease_doid].get("name", disease_doid)
                         if disease_doid in disease_ontology_graph else disease_doid)
        candidate_ranking = build_candidate_ranking(seed_results, disease_doid, disease_index, lncrna_disease_adjacency,
                                                    disease_ancestor_matrix, lncrna_names)
        ranking_path = os.path.join(case_study_dir, f"{split_name}_{disease_doid.replace(':', '_').lower()}"
                                                    f"_candidate_ranking.csv")
        candidate_ranking.to_csv(ranking_path, index=False)
        novel_candidates = candidate_ranking[~candidate_ranking["is_implied_by_ontology"]].head(top_count)
        n_implied = int(candidate_ranking["is_implied_by_ontology"].sum())
        n_implied_in_top = int(candidate_ranking.head(top_count)["is_implied_by_ontology"].sum())
        table_lines = ["| novel rank | rank | lncRNA | mean probability | sd | mean seed rank | below known | "
                       "known diseases | evidence |", "|---|---|---|---|---|---|---|---|---|"]
        for _, candidate in novel_candidates.iterrows():
            table_lines.append(f"| {candidate['novel_rank']} | {candidate['rank']} | {candidate['lncrna_name']} | "
                               f"{candidate['mean_probability']:.4f} | {candidate['probability_sd']:.4f} | "
                               f"{candidate['mean_seed_rank']:.1f} | "
                               f"{'yes' if candidate['is_below_known_disease'] else ''} | "
                               f"{candidate['n_known_diseases']} |  |")
        markdown_parts.append(
            f"## {disease_label} ({disease_doid})\n\n"
            f"{int(lncrna_disease_adjacency[:, disease_index].sum())} known lncRNAs, {len(candidate_ranking)} "
            f"candidates, of which {n_implied} implied by the ontology ({n_implied_in_top} in the top {top_count} of "
            f"all candidates). Ranking: {os.path.basename(ranking_path)}\n\n" + "\n".join(table_lines) + "\n")
    summary_path = os.path.join(case_study_dir, f"{split_name}_summary.md")
    with open(summary_path, "w") as summary_file:
        summary_file.write("\n".join(markdown_parts))
    print(f"case study of {split_name} ({len(seed_results)} seeds) -> {summary_path}", flush=True)


def run_case_study(arguments):
    os.environ["ACIIDS_EMBEDDING_DEVICE"] = arguments.device
    sys.path.insert(0, REPOSITORY_ROOT)
    os.chdir(REPOSITORY_ROOT)
    import config
    variant_tag = arguments.variant or config.REFERENCE_VARIANT_TAG
    assert variant_tag in config.VARIANTS_BY_TAG, f"unknown variant {variant_tag}"
    disease_doids = list(arguments.diseases)
    case_study_dir = build_case_study_dir(variant_tag)
    if not arguments.summarize_only:
        for seed_index in [int(seed) for seed in arguments.seeds.split(",") if seed]:
            result_path = os.path.join(case_study_dir, f"{arguments.split}_seed{seed_index}.npz")
            if os.path.exists(result_path):
                print(f"  case study seed {seed_index}: saved ({result_path})", flush=True)
                continue
            run_case_study_seed(variant_tag, arguments.split, disease_doids, seed_index, result_path)
    summarize_case_study(variant_tag, arguments.split, disease_doids, arguments.top)


if __name__ == "__main__":
    run_case_study(parse_arguments())
