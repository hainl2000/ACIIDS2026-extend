"""Cross-validation of the validation-free cross-fitted LDAGM.

Per fold (no validation set: every training pair is used for fitting):
  1. graph without the fold's test links; training pairs = positives + uniform and degree-matched negatives. With
     Variant.use_degree_matched_training_negatives False the pair classifier learns from the positives and uniform
     negatives only (1:1); the cross-fitting plan, node embeddings and test reading keep every training pair.
  2. chunk cross-fitting (chunk_cross_fitting.py): chunk graphs of the four removal scenarios, version weights from
     the graph without test links only (the test pairs are not read). The ablation without cross-fitting
     (Variant.use_cross_fitting False) has no chunk graphs: every training pair reads graph 0.
  3. node embeddings: one masked VGAE per graph, rotated onto graph 0's (cross_fitted_embeddings.py), or zero vectors.
  4. scores: the 13 structural scores of every graph (stack_features.py, KronRLS sigma fixed), the variant's subset
     (with Variant.use_context_normalization, each also as a z-score within its lncRNA's row and its disease's column
     of the same graph), quantile-normalised (fitted on the training (pair, version) rows, no labels).
  5. LDAGM gated network (cross_fitted_ldagm.py), TRAINING_EPOCHS epochs, one version per pair drawn every epoch. With
     Variant.early_stopping_patience > 0 the epoch count is chosen first on a validation hold-out of the training pairs
     (choose_early_stopping_epoch_count), then the network is fitted on every training pair for that many epochs.
     Periodic-encoding variants first choose sigma, k and d on a validation hold-out of the training pairs
     (choose_periodic_encoding_settings), then fit on every training pair. Variants with another
     Variant.pair_classifier fit a tree ensemble instead (ensemble_pair_classifiers.py), on one row per (pair,
     version) weighted by the version probability.
  6. test pairs read graph 0 (scores and node embeddings; with Variant.test_node_embedding_source "chunk_graph_mean"
     or "all_graph_mean" the node embeddings are the weighted mean of the rotated chunk-graph ones, or of every
     graph's) -> logits; AUC and AUPR per test set (uniform, degree-matched, heuristic, mixed).

    python run_cross_validation.py <variant tag|all> <split name|all> [seed index, default 0] [fold number]
    python run_cross_validation.py validation <variant tag> <split name> <seed index> <fold number>
      (validation AUC of a linear-encoding variant on the hold-out of choose_periodic_encoding_settings)
    python run_cross_validation.py embeddings <variant tag> <split name> <seed index> <fold number>
      (only the fold's node embeddings, cached; run_experiments.py runs it under its GPU slots)

Fold results: CACHE_DIR/cross_fitted_ldagm_<variant>_<split>_seed<k>_fold<k>.npz (delete them after changing the model);
summary: LOG_DIR/cross_fitted_ldagm/summary_<split>.csv. Variant tags: config.VARIANTS_BY_TAG.
"""
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
REPO_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO_DIR)
os.chdir(REPO_DIR)

import dataclasses
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import QuantileTransformer

import chunk_cross_fitting
import config
import cross_fitted_embeddings
import cross_fitted_ldagm
import dataset_files
import disease_ontology
import ensemble_pair_classifiers
import leaf_splits
import seeds
from periodic_feature_embedding import PeriodicEncodingSettings
import stack_features

torch.set_num_threads(1)
MODEL_NAME = "cross_fitted_ldagm"


@dataclass
class SplitContext:
    """Inputs shared by the folds of a split: disease names (column order), Disease Ontology graph, disease ancestor
    matrix (n_diseases, n_diseases) and the degree-matched negatives aligned with positive_ij.npy."""
    disease_names: list
    disease_ontology_graph: object
    disease_ancestor_matrix: np.ndarray
    degree_matched_negative_pairs: np.ndarray


def build_split_context(split_name):
    """SplitContext of a split. A split of a published dataset (MeSH-named diseases, data/paper_datasets) takes its
    Disease-Ontology structure from the DOIDs of basic/disease.csv: disease_names = the DOID, or "unmapped:<name>" for
    a disease without one (outside the ontology), and the ancestor matrix of leaf_splits (which allows repeated
    DOIDs). Our splits keep the code path of the reported runs."""
    disease_ontology_graph = disease_ontology.load_disease_ontology_graph()
    if dataset_files.has_disease_doid_table(split_name):
        disease_doids = dataset_files.load_disease_doids(split_name)
        disease_names = [disease_doid if disease_doid is not None else f"unmapped:{published_name}"
                         for disease_doid, published_name in zip(disease_doids,
                                                                 dataset_files.load_disease_names(split_name))]
        disease_ancestor_matrix = leaf_splits.build_disease_ancestor_matrix_from_doids(disease_doids,
                                                                                       disease_ontology_graph)
    else:
        disease_names = dataset_files.load_disease_names(split_name)
        disease_ancestor_matrix = disease_ontology.build_disease_ancestor_matrix(disease_names, disease_ontology_graph)
    return SplitContext(disease_names=disease_names, disease_ontology_graph=disease_ontology_graph,
                        disease_ancestor_matrix=disease_ancestor_matrix,
                        degree_matched_negative_pairs=dataset_files.load_degree_matched_negative_pairs(split_name))


def build_device_suffix(variant_tag):
    """"_<device type>" in the result file names of a variant with node embeddings trained on another device than the
    CPU (config.EMBEDDING_DEVICE), so its results never mix with CPU ones; "" otherwise."""
    device_type = torch.device(config.EMBEDDING_DEVICE).type
    return f"_{device_type}" if device_type != "cpu" and config.VARIANTS_BY_TAG[variant_tag].use_node_embeddings else ""


def build_fold_result_path(variant_tag, split_name, seed_index, fold_index):
    return (f"{config.CACHE_DIR}/{MODEL_NAME}_{variant_tag}_{split_name}_seed{seed_index}_fold{fold_index + 1}"
            f"{build_device_suffix(variant_tag)}.npz")


def _quantile_normalize(train_features_by_version, version_probabilities, test_features_by_set):
    """Quantile transform to a normal distribution, fitted on the training (pair, version) rows that can be drawn.
    Without scores (feature set "no_scores") the empty arrays are returned unchanged."""
    n_features = train_features_by_version.shape[-1]
    if n_features == 0:
        return train_features_by_version, test_features_by_set
    quantile_transformer = QuantileTransformer(
        n_quantiles=config.QUANTILE_TRANSFORM_N_QUANTILES, output_distribution="normal",
        random_state=seeds.QUANTILE_TRANSFORM_SEED).fit(train_features_by_version[version_probabilities > 0])
    normalized_train_features_by_version = quantile_transformer.transform(
        train_features_by_version.reshape(-1, n_features)).reshape(train_features_by_version.shape)
    normalized_test_features_by_set = {set_name: quantile_transformer.transform(features)
                                       for set_name, features in test_features_by_set.items()}
    return normalized_train_features_by_version, normalized_test_features_by_set


@dataclass
class FoldInputs:
    """One fold's inputs, shared by every network fitted on it; pairs are node ids. used_train_pairs (n_used, 2) and
    used_train_labels (n_used,): the training pairs with at least one version. node_embeddings_by_graph: (n_graphs,
    n_nodes, EMBEDDING_DIM) tensor, plus one last slice (the chunk-graph or all-graph mean) when the variant's test
    pairs read it.
    train_features_by_version (n_used, n_versions, n_features) and test_features_by_set {test set: (n_pairs,
    n_features)}: the variant's scores, not normalised. test_embedding_graph_index: the slice of node_embeddings_by_graph
    the test pairs read (0 = graph 0)."""
    pairs_by_set: dict
    labels_by_set: dict
    test_set_names: list
    n_lncrnas: int
    cross_fitting_plan: chunk_cross_fitting.CrossFittingPlan
    used_train_pairs: np.ndarray
    used_train_labels: np.ndarray
    node_embeddings_by_graph: torch.Tensor
    train_features_by_version: np.ndarray
    test_features_by_set: dict
    test_embedding_graph_index: int = 0


def build_variant_cross_fitting_plan(variant, lncrna_disease_adjacency, pairs_by_set, labels_by_set, split_context,
                                     fold_index, seed_index):
    """The variant's CrossFittingPlan of the binary graph without test links: the chunk graphs of its scenarios, or,
    with Variant.use_cross_fitting False, graph 0 alone."""
    if not variant.use_cross_fitting:
        return chunk_cross_fitting.build_plan_without_cross_fitting(
            lncrna_disease_adjacency, len(pairs_by_set["train"]), split_context.disease_ancestor_matrix)
    return chunk_cross_fitting.build_cross_fitting_plan(
        lncrna_disease_adjacency, pairs_by_set["train"], labels_by_set["train"], split_context.disease_names,
        split_context.disease_ontology_graph, split_context.disease_ancestor_matrix,
        seeds.compute_cross_fit_seed(fold_index, seed_index), variant.excluded_chunking_scenarios,
        variant.n_cross_fit_chunks, variant.use_input_derived_version_weights)


def compute_fold_node_embeddings(variant, graph_without_test_links, cross_fitting_plan, fold_index, seed_index,
                                 split_context, cache_run_label=None):
    """(n_graphs, n_nodes, node_embedding_dim) tensor: the variant's cross-fitted node embeddings of every graph of the
    plan (trained on config.EMBEDDING_DEVICE, or read from the cache; cache_run_label as in
    cross_fitted_embeddings.load_or_compute_graph_node_embeddings)."""
    return cross_fitted_embeddings.compute_cross_fitted_node_embeddings(
        graph_without_test_links, cross_fitting_plan.graph_adjacencies, fold_index, seed_index,
        variant.node_embedding_model,
        scenario_probabilities_by_graph=chunk_cross_fitting.build_scenario_probabilities_by_graph(cross_fitting_plan),
        ontology_context=cross_fitted_embeddings.DiseaseOntologyContext(
            split_context.disease_names, split_context.disease_ontology_graph, split_context.disease_ancestor_matrix),
        embedding_dim=variant.node_embedding_dim, mask_edge_rate=variant.mask_edge_rate,
        mask_row_rate=variant.mask_row_rate, cache_run_label=cache_run_label, vgae_encoder=variant.vgae_encoder)


def run_embedding_fold(variant_tag, split_name, fold_index, seed_index, split_context):
    """Only train (or read) and cache the fold's node embeddings of the variant, for every graph of its plan; no
    classifier. run_experiments.py runs it first, holding one of its GPU slots, then the fold's classifier commands."""
    variant = config.VARIANTS_BY_TAG[variant_tag]
    if not variant.use_node_embeddings:
        return
    start_time = time.time()
    pairs_by_set, labels_by_set = dataset_files.build_pairs_by_set(split_name, fold_index,
                                                                   split_context.degree_matched_negative_pairs)
    graph_without_test_links = dataset_files.build_graph_without_test_links(split_name, fold_index)
    cross_fitting_plan = build_variant_cross_fitting_plan(
        variant, (graph_without_test_links.lncrna_disease_adjacency > 0).astype(float), pairs_by_set, labels_by_set,
        split_context, fold_index, seed_index)
    node_embeddings_by_graph = compute_fold_node_embeddings(variant, graph_without_test_links, cross_fitting_plan,
                                                            fold_index, seed_index, split_context)
    print(f"  [{split_name}] {variant.node_embedding_model} (size {variant.node_embedding_dim}) seed {seed_index} fold "
          f"{fold_index + 1}: embeddings of {len(node_embeddings_by_graph)} graphs on {config.EMBEDDING_DEVICE} | "
          f"{time.time() - start_time:.0f}s", flush=True)


def build_fold_inputs(variant, split_name, fold_index, seed_index, split_context):
    """Steps 1-4 of the module docstring (scores not yet normalised)."""
    pairs_by_set, labels_by_set = dataset_files.build_pairs_by_set(split_name, fold_index,
                                                                   split_context.degree_matched_negative_pairs)
    test_set_names = [set_name for set_name in config.TEST_SET_NAMES if set_name in pairs_by_set]
    graph_without_test_links = dataset_files.build_graph_without_test_links(split_name, fold_index)
    classifier_train_pair_mask = None
    if not variant.use_degree_matched_training_negatives:
        degree_matched_negative_mask = dataset_files.build_train_degree_matched_negative_mask(
            split_name, fold_index, split_context.degree_matched_negative_pairs)
        assert len(degree_matched_negative_mask) == len(pairs_by_set["train"])
        assert not labels_by_set["train"][degree_matched_negative_mask].any()
        expected_degree_matched_pairs = split_context.degree_matched_negative_pairs[
            dataset_files.load_fold_pairs(split_name, fold_index).positive_fold_indices[fold_index]["train"]]
        assert sorted(map(tuple, pairs_by_set["train"][degree_matched_negative_mask].tolist())) == \
            sorted(map(tuple, expected_degree_matched_pairs.tolist()))
        classifier_train_pair_mask = ~degree_matched_negative_mask
    return build_graph_inputs(variant, graph_without_test_links, pairs_by_set, labels_by_set, test_set_names,
                              split_context, fold_index, seed_index, classifier_train_pair_mask)


def build_graph_inputs(variant, training_graph, pairs_by_set, labels_by_set, test_set_names, split_context,
                       fold_index, seed_index, classifier_train_pair_mask=None, cache_run_label=None):
    """Steps 2-4 of the module docstring on a given training graph (a HeterogeneousGraph: the graph without a fold's
    test links, or the case study's full graph) and pairs: pairs_by_set["train"] (n_train_pairs, 2) node ids with
    labels_by_set["train"], and the pairs to score, pairs_by_set[name] for name in test_set_names (their labels are
    only kept). classifier_train_pair_mask (n_train_pairs,) bool: the training pairs the pair classifier learns from
    (None = all); the cross-fitting plan, node embeddings and test reading keep every training pair. The seeds come
    from fold_index and seed_index; cache_run_label as in cross_fitted_embeddings.load_or_compute_graph_node_embeddings.
    Returns FoldInputs (scores not yet normalised)."""
    lncrna_disease_adjacency = (training_graph.lncrna_disease_adjacency > 0).astype(float)
    n_lncrnas = lncrna_disease_adjacency.shape[0]

    cross_fitting_plan = build_variant_cross_fitting_plan(variant, lncrna_disease_adjacency, pairs_by_set,
                                                          labels_by_set, split_context, fold_index, seed_index)
    embedding_cross_fitting_plan = cross_fitting_plan   # the node embeddings and the test reading come from it
    if classifier_train_pair_mask is not None:
        cross_fitting_plan = chunk_cross_fitting.build_plan_restricted_to_train_pairs(
            cross_fitting_plan, classifier_train_pair_mask)
    used_train_pairs = pairs_by_set["train"][cross_fitting_plan.used_train_pair_mask]
    used_train_labels = labels_by_set["train"][cross_fitting_plan.used_train_pair_mask]
    n_graphs = len(cross_fitting_plan.graph_adjacencies)

    if variant.use_node_embeddings:
        node_embeddings_by_graph = compute_fold_node_embeddings(variant, training_graph, embedding_cross_fitting_plan,
                                                                fold_index, seed_index, split_context,
                                                                cache_run_label)
    else:
        n_nodes = n_lncrnas + lncrna_disease_adjacency.shape[1] + training_graph.mirna_disease_adjacency.shape[0]
        node_embeddings_by_graph = torch.zeros(n_graphs, n_nodes, config.EMBEDDING_DIM)
    test_embedding_graph_index = 0
    if variant.test_node_embedding_source != "graph_without_test_links":
        # appended as a last slice, never drawn in training (versions read graphs 1 .. n_graphs - 1)
        test_graph_weights = (chunk_cross_fitting.compute_chunk_graph_weights(embedding_cross_fitting_plan)
                              if variant.test_node_embedding_source == "chunk_graph_mean"
                              else chunk_cross_fitting.compute_all_graph_weights(embedding_cross_fitting_plan))
        test_node_embeddings = cross_fitted_embeddings.compute_weighted_mean_node_embeddings(
            node_embeddings_by_graph, test_graph_weights)
        node_embeddings_by_graph = torch.cat([node_embeddings_by_graph, test_node_embeddings[None]])
        test_embedding_graph_index = n_graphs

    feature_maps_by_graph = stack_features.compute_feature_maps_by_graph(
        cross_fitting_plan.graph_adjacencies, training_graph, [config.KRONRLS_SIGMA] * 2)
    feature_indices = config.FEATURE_INDICES_BY_SET_NAME[variant.feature_set_name]
    if variant.use_context_normalization:
        # the variant's scores, then their row and column z-scores on each graph; every column is kept
        feature_maps_by_graph = [
            stack_features.build_context_normalized_feature_maps(feature_maps[..., feature_indices])
            for feature_maps in feature_maps_by_graph]
        feature_indices = list(range(feature_maps_by_graph[0].shape[-1]))
    train_features_by_version = stack_features.build_train_features_by_version(
        feature_maps_by_graph, cross_fitting_plan.graph_indices_by_version, used_train_pairs, n_lncrnas)[
        ..., feature_indices]
    test_features_by_set = {}
    for set_name in test_set_names:
        test_pairs = pairs_by_set[set_name]
        test_features_by_set[set_name] = feature_maps_by_graph[0][test_pairs[:, 0], test_pairs[:, 1] - n_lncrnas][
            ..., feature_indices]
    return FoldInputs(pairs_by_set=pairs_by_set, labels_by_set=labels_by_set, test_set_names=test_set_names,
                      n_lncrnas=n_lncrnas, cross_fitting_plan=cross_fitting_plan, used_train_pairs=used_train_pairs,
                      used_train_labels=used_train_labels, node_embeddings_by_graph=node_embeddings_by_graph,
                      train_features_by_version=train_features_by_version, test_features_by_set=test_features_by_set,
                      test_embedding_graph_index=test_embedding_graph_index)


def build_pair_classifier(variant, fold_inputs, periodic_encoding_settings):
    """The variant's untrained network (periodic_encoding_settings None = linear score branch)."""
    return cross_fitted_ldagm.CrossFittedLDAGM(
        fold_inputs.node_embeddings_by_graph, fold_inputs.n_lncrnas, fold_inputs.train_features_by_version.shape[-1],
        hidden_dim=variant.ldagm_hidden_dim, periodic_encoding_settings=periodic_encoding_settings,
        branch_combination=variant.branch_combination)


def _build_validation_pair_mask(labels, rng):
    """(n_pairs,) bool: a random PERIODIC_VALIDATION_RATE of the pairs of each label."""
    validation_pair_mask = np.zeros(len(labels), dtype=bool)
    for label in (0.0, 1.0):
        label_pair_indices = np.flatnonzero(labels == label)
        n_validation_pairs = int(round(config.PERIODIC_VALIDATION_RATE * len(label_pair_indices)))
        validation_pair_mask[rng.permutation(label_pair_indices)[:n_validation_pairs]] = True
    return validation_pair_mask


@dataclass
class ValidationHoldout:
    """A random PERIODIC_VALIDATION_RATE of each label's used training pairs (validation) and the others (fit), with
    their scores quantile-normalised by a transform fitted on the fit rows only: normalized_fit_features_by_version
    (n_fit, n_versions, n_features), normalized_validation_features_by_version (n_validation, n_versions, n_features)."""
    fit_pair_mask: np.ndarray
    validation_pair_mask: np.ndarray
    normalized_fit_features_by_version: np.ndarray
    normalized_validation_features_by_version: np.ndarray


def build_validation_holdout(fold_inputs, fold_index, seed_index):
    validation_pair_mask = _build_validation_pair_mask(fold_inputs.used_train_labels, np.random.default_rng(
        seeds.compute_periodic_validation_split_seed(fold_index, seed_index)))
    fit_pair_mask = ~validation_pair_mask
    train_features_by_version = fold_inputs.train_features_by_version
    validation_features_by_version = train_features_by_version[validation_pair_mask]
    n_validation_pairs, n_versions, n_features = validation_features_by_version.shape
    normalized_fit_features_by_version, normalized_validation_features_by_set = _quantile_normalize(
        train_features_by_version[fit_pair_mask], fold_inputs.cross_fitting_plan.version_probabilities[fit_pair_mask],
        {"validation": validation_features_by_version.reshape(n_validation_pairs * n_versions, n_features)})
    return ValidationHoldout(
        fit_pair_mask=fit_pair_mask, validation_pair_mask=validation_pair_mask,
        normalized_fit_features_by_version=normalized_fit_features_by_version,
        normalized_validation_features_by_version=normalized_validation_features_by_set["validation"].reshape(
            validation_features_by_version.shape))


def compute_holdout_validation_auc(variant, fold_inputs, validation_holdout, periodic_encoding_settings, fold_index,
                                   seed_index):
    """Validation AUC of the variant's network fitted on the fit pairs, in drawn versions, as in run_fold. A validation
    pair is scored on the graphs of its versions, where its own link is hidden (never on graph 0, which holds it), its
    logits averaged with its version probabilities. The test pairs are not read."""
    cross_fitting_plan = fold_inputs.cross_fitting_plan
    fit_pair_mask, validation_pair_mask = validation_holdout.fit_pair_mask, validation_holdout.validation_pair_mask
    if variant.pair_classifier != "ldagm":
        model = ensemble_pair_classifiers.train_ensemble_pair_classifier(
            variant.pair_classifier, fold_inputs.node_embeddings_by_graph, fold_inputs.used_train_pairs[fit_pair_mask],
            fold_inputs.used_train_labels[fit_pair_mask], cross_fitting_plan.graph_indices_by_version[fit_pair_mask],
            cross_fitting_plan.version_probabilities[fit_pair_mask],
            validation_holdout.normalized_fit_features_by_version,
            seeds.compute_pair_classifier_seed(fold_index, seed_index))
        validation_logits = ensemble_pair_classifiers.predict_expected_version_logits(
            model, fold_inputs.node_embeddings_by_graph, fold_inputs.used_train_pairs[validation_pair_mask],
            cross_fitting_plan.graph_indices_by_version[validation_pair_mask],
            cross_fitting_plan.version_probabilities[validation_pair_mask],
            validation_holdout.normalized_validation_features_by_version)
        return roc_auc_score(fold_inputs.used_train_labels[validation_pair_mask], validation_logits)
    seeds.seed_global_generators(seeds.compute_pair_classifier_seed(fold_index, seed_index))
    model = build_pair_classifier(variant, fold_inputs, periodic_encoding_settings)
    cross_fitted_ldagm.train_cross_fitted_ldagm(
        model, fold_inputs.used_train_pairs[fit_pair_mask], fold_inputs.used_train_labels[fit_pair_mask],
        cross_fitting_plan.graph_indices_by_version[fit_pair_mask],
        cross_fitting_plan.version_probabilities[fit_pair_mask], validation_holdout.normalized_fit_features_by_version,
        np.random.default_rng(seeds.compute_version_draw_seed(fold_index, seed_index)))
    validation_logits = cross_fitted_ldagm.predict_expected_version_logits(
        model, fold_inputs.used_train_pairs[validation_pair_mask],
        cross_fitting_plan.graph_indices_by_version[validation_pair_mask],
        cross_fitting_plan.version_probabilities[validation_pair_mask],
        validation_holdout.normalized_validation_features_by_version)
    return roc_auc_score(fold_inputs.used_train_labels[validation_pair_mask], validation_logits)


def choose_periodic_encoding_settings(variant, fold_inputs, validation_holdout, fold_index, seed_index):
    """Choose sigma, then k, then d of the periodic feature encoding (config.PERIODIC_*_CANDIDATES) on the validation
    hold-out. Returns (chosen PeriodicEncodingSettings, {PeriodicEncodingSettings: validation AUC} of every setting
    tried, in the order tried)."""
    validation_auc_by_settings = {}

    def compute_settings_validation_auc(settings):
        if settings not in validation_auc_by_settings:
            validation_auc_by_settings[settings] = compute_holdout_validation_auc(
                variant, fold_inputs, validation_holdout, settings, fold_index, seed_index)
        return validation_auc_by_settings[settings]

    chosen_settings = PeriodicEncodingSettings(config.PERIODIC_FREQUENCY_INIT_STD_CANDIDATES[0],
                                               config.PERIODIC_N_FREQUENCIES_CANDIDATES[0],
                                               config.PERIODIC_EMBEDDING_DIM_CANDIDATES[0])
    for setting_name, candidates in (("frequency_init_std", config.PERIODIC_FREQUENCY_INIT_STD_CANDIDATES),
                                     ("n_frequencies", config.PERIODIC_N_FREQUENCIES_CANDIDATES),
                                     ("embedding_dim", config.PERIODIC_EMBEDDING_DIM_CANDIDATES)):
        candidate_settings = [dataclasses.replace(chosen_settings, **{setting_name: candidate})
                              for candidate in candidates]
        chosen_settings = max(candidate_settings, key=compute_settings_validation_auc)   # ties keep the earlier
    return chosen_settings, validation_auc_by_settings


def choose_early_stopping_epoch_count(variant, fold_inputs, validation_holdout, periodic_encoding_settings,
                                      fold_index, seed_index):
    """(epoch count, (n_epochs_run,) validation AUC after each epoch): LDAGM fitted on the fit pairs of the
    validation hold-out, its validation AUC (as compute_holdout_validation_auc) after every epoch, stopped after
    variant.early_stopping_patience epochs without a better one or at config.EARLY_STOPPING_MAX_EPOCHS; the epoch
    count is that of the best validation AUC (the first, on ties). The test pairs are not read."""
    cross_fitting_plan = fold_inputs.cross_fitting_plan
    fit_pair_mask, validation_pair_mask = validation_holdout.fit_pair_mask, validation_holdout.validation_pair_mask
    validation_labels = fold_inputs.used_train_labels[validation_pair_mask]
    seeds.seed_global_generators(seeds.compute_pair_classifier_seed(fold_index, seed_index))
    model = build_pair_classifier(variant, fold_inputs, periodic_encoding_settings)
    validation_aucs = []

    def record_validation_auc_and_check_stop():
        validation_logits = cross_fitted_ldagm.predict_expected_version_logits(
            model, fold_inputs.used_train_pairs[validation_pair_mask],
            cross_fitting_plan.graph_indices_by_version[validation_pair_mask],
            cross_fitting_plan.version_probabilities[validation_pair_mask],
            validation_holdout.normalized_validation_features_by_version)
        validation_aucs.append(roc_auc_score(validation_labels, validation_logits))
        return len(validation_aucs) - 1 - int(np.argmax(validation_aucs)) >= variant.early_stopping_patience

    cross_fitted_ldagm.train_cross_fitted_ldagm(
        model, fold_inputs.used_train_pairs[fit_pair_mask], fold_inputs.used_train_labels[fit_pair_mask],
        cross_fitting_plan.graph_indices_by_version[fit_pair_mask],
        cross_fitting_plan.version_probabilities[fit_pair_mask], validation_holdout.normalized_fit_features_by_version,
        np.random.default_rng(seeds.compute_version_draw_seed(fold_index, seed_index)),
        n_epochs=config.EARLY_STOPPING_MAX_EPOCHS, stop_after_epoch=record_validation_auc_and_check_stop)
    return int(np.argmax(validation_aucs)) + 1, np.array(validation_aucs)


def predict_test_logits_by_set(variant, fold_inputs, periodic_encoding_settings, fold_index, seed_index,
                               n_epochs=config.TRAINING_EPOCHS):
    """Steps 5-6: fit the variant's network on every used training pair (LDAGM: for n_epochs epochs), then
    {test set: (n_pairs,) logits}: scores of graph 0, node embeddings at fold_inputs.test_embedding_graph_index."""
    cross_fitting_plan = fold_inputs.cross_fitting_plan
    normalized_train_features_by_version, normalized_test_features_by_set = _quantile_normalize(
        fold_inputs.train_features_by_version, cross_fitting_plan.version_probabilities,
        fold_inputs.test_features_by_set)
    if variant.pair_classifier != "ldagm":
        model = ensemble_pair_classifiers.train_ensemble_pair_classifier(
            variant.pair_classifier, fold_inputs.node_embeddings_by_graph, fold_inputs.used_train_pairs,
            fold_inputs.used_train_labels, cross_fitting_plan.graph_indices_by_version,
            cross_fitting_plan.version_probabilities, normalized_train_features_by_version,
            seeds.compute_pair_classifier_seed(fold_index, seed_index))
        return {set_name: ensemble_pair_classifiers.predict_ensemble_pair_logits(
                    model, fold_inputs.node_embeddings_by_graph, fold_inputs.pairs_by_set[set_name],
                    normalized_test_features_by_set[set_name], fold_inputs.test_embedding_graph_index)
                for set_name in fold_inputs.test_set_names}
    seeds.seed_global_generators(seeds.compute_pair_classifier_seed(fold_index, seed_index))
    model = build_pair_classifier(variant, fold_inputs, periodic_encoding_settings)
    cross_fitted_ldagm.train_cross_fitted_ldagm(
        model, fold_inputs.used_train_pairs, fold_inputs.used_train_labels, cross_fitting_plan.graph_indices_by_version,
        cross_fitting_plan.version_probabilities, normalized_train_features_by_version,
        np.random.default_rng(seeds.compute_version_draw_seed(fold_index, seed_index)), n_epochs=n_epochs)
    return {set_name: cross_fitted_ldagm.predict_pair_logits(model, fold_inputs.pairs_by_set[set_name],
                                                             normalized_test_features_by_set[set_name],
                                                             fold_inputs.test_embedding_graph_index)
            for set_name in fold_inputs.test_set_names}


def _save_npz(result_path, arrays_by_key):
    """Write through a partial file, so a stopped run never leaves a truncated result."""
    os.makedirs(os.path.dirname(result_path), exist_ok=True)
    partial_path = f"{result_path[:-4]}.{os.getpid()}.partial.npz"
    np.savez(partial_path, **arrays_by_key)
    os.replace(partial_path, result_path)


def run_fold(variant_tag, split_name, fold_index, seed_index, split_context):
    """Train and test one fold; returns and caches {"<test set>_labels", "<test set>_logits", plan statistics}."""
    result_path = build_fold_result_path(variant_tag, split_name, seed_index, fold_index)
    if os.path.exists(result_path):
        return dict(np.load(result_path))
    variant = config.VARIANTS_BY_TAG[variant_tag]
    start_time = time.time()
    fold_inputs = build_fold_inputs(variant, split_name, fold_index, seed_index, split_context)
    cross_fitting_plan = fold_inputs.cross_fitting_plan
    periodic_encoding_settings = None
    if variant.feature_encoding == "periodic":
        validation_holdout = build_validation_holdout(fold_inputs, fold_index, seed_index)
        periodic_encoding_settings, validation_auc_by_settings = choose_periodic_encoding_settings(
            variant, fold_inputs, validation_holdout, fold_index, seed_index)
    n_epochs, early_stopping_validation_aucs = config.TRAINING_EPOCHS, None
    if variant.early_stopping_patience > 0:
        n_epochs, early_stopping_validation_aucs = choose_early_stopping_epoch_count(
            variant, fold_inputs, build_validation_holdout(fold_inputs, fold_index, seed_index),
            periodic_encoding_settings, fold_index, seed_index)
    test_logits_by_set = predict_test_logits_by_set(variant, fold_inputs, periodic_encoding_settings, fold_index,
                                                    seed_index, n_epochs)

    fold_result = {"version_weights": np.array(cross_fitting_plan.version_weights),
                   "ancestor_closure_share": cross_fitting_plan.ancestor_closure_share,
                   "unlinked_lncrna_share": cross_fitting_plan.unlinked_lncrna_share,
                   "n_graphs": len(cross_fitting_plan.graph_adjacencies),
                   "n_train_pairs": len(fold_inputs.pairs_by_set["train"]),
                   "n_used_train_pairs": len(fold_inputs.used_train_pairs),
                   "n_training_epochs": n_epochs,
                   "embedding_device": config.EMBEDDING_DEVICE if variant.use_node_embeddings else "none"}
    if early_stopping_validation_aucs is not None:
        fold_result["early_stopping_validation_auc_by_epoch"] = early_stopping_validation_aucs
    if periodic_encoding_settings is not None:
        # settings as rows (frequency_init_std, n_frequencies, embedding_dim), in the order they were tried
        fold_result["tried_periodic_settings"] = np.array([dataclasses.astuple(settings)
                                                           for settings in validation_auc_by_settings], dtype=float)
        fold_result["tried_periodic_settings_validation_auc"] = np.array(list(validation_auc_by_settings.values()))
        fold_result["chosen_periodic_settings"] = np.array(dataclasses.astuple(periodic_encoding_settings), dtype=float)
        fold_result["n_validation_pairs"] = int(validation_holdout.validation_pair_mask.sum())
    for set_name in fold_inputs.test_set_names:
        fold_result[f"{set_name}_labels"] = fold_inputs.labels_by_set[set_name]
        fold_result[f"{set_name}_logits"] = test_logits_by_set[set_name]
    fold_result["runtime_seconds"] = round(time.time() - start_time)
    _save_npz(result_path, fold_result)
    auc_text = " ".join(f"{config.PAPER_LABEL_BY_TEST_SET[set_name]} "
                        f"{roc_auc_score(fold_result[f'{set_name}_labels'], fold_result[f'{set_name}_logits']):.4f}"
                        for set_name in fold_inputs.test_set_names)
    epoch_text = f" | {n_epochs} epochs (early stopping)" if early_stopping_validation_aucs is not None else ""
    print(f"  [{split_name}] {variant_tag} seed {seed_index} fold {fold_index + 1}: {auc_text}{epoch_text} | "
          f"{fold_result['runtime_seconds']}s", flush=True)
    return fold_result


def build_validation_result_path(variant_tag, split_name, seed_index, fold_index):
    return (f"{config.CACHE_DIR}/{MODEL_NAME}_validation_{variant_tag}_{split_name}_seed{seed_index}_"
            f"fold{fold_index + 1}{build_device_suffix(variant_tag)}.npz")


def run_validation_fold(variant_tag, split_name, fold_index, seed_index, split_context):
    """Validation AUC of a linear-encoding variant on the fold's validation hold-out (to compare architectures without
    the test pairs); returns and caches {"holdout_validation_auc", "n_validation_pairs"}."""
    result_path = build_validation_result_path(variant_tag, split_name, seed_index, fold_index)
    if os.path.exists(result_path):
        return dict(np.load(result_path))
    variant = config.VARIANTS_BY_TAG[variant_tag]
    assert variant.feature_encoding == "linear", "periodic variants record their validation AUCs in run_fold"
    fold_inputs = build_fold_inputs(variant, split_name, fold_index, seed_index, split_context)
    validation_holdout = build_validation_holdout(fold_inputs, fold_index, seed_index)
    validation_result = {"holdout_validation_auc": compute_holdout_validation_auc(
                             variant, fold_inputs, validation_holdout, None, fold_index, seed_index),
                         "n_validation_pairs": int(validation_holdout.validation_pair_mask.sum()),
                         "embedding_device": config.EMBEDDING_DEVICE if variant.use_node_embeddings else "none"}
    _save_npz(result_path, validation_result)
    print(f"  [{split_name}] {variant_tag} seed {seed_index} fold {fold_index + 1}: validation AUC "
          f"{validation_result['holdout_validation_auc']:.4f}", flush=True)
    return validation_result


def build_split_summary(variant_tags, split_name, seed_index):
    """DataFrame, one row per (variant, test set) whose folds are all done: fold-mean AUC and AUPR."""
    n_folds = dataset_files.load_n_folds(split_name)
    summary_rows = []
    for variant_tag in variant_tags:
        result_paths = [build_fold_result_path(variant_tag, split_name, seed_index, fold_index)
                        for fold_index in range(n_folds)]
        if not all(map(os.path.exists, result_paths)):
            continue
        fold_results = [np.load(path) for path in result_paths]
        for set_name in config.TEST_SET_NAMES:
            if f"{set_name}_labels" not in fold_results[0]:
                continue
            summary_rows.append({
                "variant": variant_tag, "split": split_name, "seed_index": seed_index, "test_set": set_name,
                "paper_label": config.PAPER_LABEL_BY_TEST_SET[set_name], "n_folds": n_folds,
                "auc_mean": np.mean([roc_auc_score(fold_result[f"{set_name}_labels"],
                                                   fold_result[f"{set_name}_logits"]) for fold_result in fold_results]),
                "aupr_mean": np.mean([average_precision_score(fold_result[f"{set_name}_labels"],
                                                              fold_result[f"{set_name}_logits"])
                                      for fold_result in fold_results])})
    return pd.DataFrame(summary_rows)


def run_cross_validation(variant_tags, split_names, seed_index, fold_indices=None):
    summary_dir = f"{config.LOG_DIR}/{MODEL_NAME}"
    os.makedirs(summary_dir, exist_ok=True)
    for split_name in split_names:
        split_context = build_split_context(split_name)
        for variant_tag in variant_tags:
            for fold_index in (fold_indices if fold_indices is not None
                               else range(dataset_files.load_n_folds(split_name))):
                run_fold(variant_tag, split_name, fold_index, seed_index, split_context)
        split_summary = build_split_summary(list(config.VARIANTS_BY_TAG), split_name, seed_index)
        if not split_summary.empty:
            split_summary.to_csv(f"{summary_dir}/summary_{split_name}.csv", index=False)
            print(split_summary.pivot(index="variant", columns="paper_label", values="auc_mean")
                  .round(4).to_string(), flush=True)


if __name__ == "__main__":
    # python run_cross_validation.py validation|embeddings <variant> <split> <seed> <fold>
    if sys.argv[1] in ("validation", "embeddings"):
        fold_function = run_validation_fold if sys.argv[1] == "validation" else run_embedding_fold
        variant_tag, split_name = sys.argv[2], sys.argv[3]
        fold_function(variant_tag, split_name, int(sys.argv[5]) - 1, int(sys.argv[4]), build_split_context(split_name))
        sys.exit()
    requested_variant, requested_split = sys.argv[1], sys.argv[2]
    variant_tags = list(config.VARIANTS_BY_TAG) if requested_variant == "all" else [requested_variant]
    assert all(variant_tag in config.VARIANTS_BY_TAG for variant_tag in variant_tags), \
        f"unknown variant {requested_variant}; tags: {list(config.VARIANTS_BY_TAG)}"
    split_names = list(config.SPLITS) if requested_split == "all" else [requested_split]
    run_cross_validation(variant_tags, split_names, int(sys.argv[3]) if len(sys.argv) > 3 else 0,
                         [int(sys.argv[4]) - 1] if len(sys.argv) > 4 else None)
