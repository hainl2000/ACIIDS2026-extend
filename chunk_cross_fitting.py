"""Split-consistent cross-fitting with input-derived version weights (MCI in the old repo's notes).

Every training pair gets up to four versions, one per removal scenario (config.CHUNKING_SCENARIOS), each cut into
N_CROSS_FIT_CHUNKS chunks (a variant may set another number). A version reads its scores and node embeddings from the chunk graph that lacks the pair's
own chunk, so a training pair sees its graph the way a test pair sees the graph without test links:
  pair    random positive cells are removed                                  (random test split)
  row     every link of the chunk's lncRNAs is removed                       (cold-start lncRNA test split)
  family  (lncRNA, Disease-Ontology family) groups are removed               (disease-family test split)
  leaf    Disease-Ontology leaves are removed with the ancestors no remaining leaf supports (leaf test split)
The version weights come from the graph without test links only (no test pairs, no test labels):
  rho = ancestor closure share of the graph, s = share of the graph's lncRNAs without a known link,
  w_pair = (1 - s)(1 - rho)/4, w_row = (1 - s)/4 + s, w_family = (1 - s)/4, w_leaf = (1 - s)(1 + rho)/4
  (the ablation with equal weights gives every kept scenario the same weight; the chunk graphs stay the same).
Every epoch each training pair is shown in one version, drawn with probability w_v / (sum over its versions).
Cells are (lncrna_index, disease_index) rows; pairs are node ids.
"""
from dataclasses import dataclass

import numpy as np

import config
import disease_ontology

PAIR_SCENARIO_INDEX, ROW_SCENARIO_INDEX, FAMILY_SCENARIO_INDEX, LEAF_SCENARIO_INDEX = range(4)


@dataclass
class RemovalUnits:
    """What a chunk can remove from a lncRNA-disease graph.
    positive_cell_indices (n_positives, 2); family_group_lncrna_indices (n_groups,): the lncRNA of each (lncRNA,
    disease family) group; family_group_cell_indices (n_group_cells, 2): the cells of every group, group after group;
    cell_family_group_indices (n_group_cells,): the group of each of those cells; leaf_cell_indices (n_leaves, 2):
    positive cells whose disease is no Disease-Ontology ancestor of another positive disease of the same lncRNA."""
    positive_cell_indices: np.ndarray
    family_group_lncrna_indices: np.ndarray
    family_group_cell_indices: np.ndarray
    cell_family_group_indices: np.ndarray
    leaf_cell_indices: np.ndarray


@dataclass
class ChunkUniforms:
    """Uniform numbers in [0, 1) shared by every scenario, drawn in this field order: lncrna_scenario_uniforms and
    lncrna_row_chunk_uniforms (n_lncrnas,), positive_cell_chunk_uniforms (n_positives,), family_group_chunk_uniforms
    (n_groups,), leaf_cell_chunk_uniforms (n_leaves,), train_pair_chunk_uniforms (n_train_pairs,)."""
    lncrna_scenario_uniforms: np.ndarray
    lncrna_row_chunk_uniforms: np.ndarray
    positive_cell_chunk_uniforms: np.ndarray
    family_group_chunk_uniforms: np.ndarray
    leaf_cell_chunk_uniforms: np.ndarray
    train_pair_chunk_uniforms: np.ndarray


@dataclass
class CrossFittingPlan:
    """graph_adjacencies: [n_graphs] lncRNA-disease adjacencies (n_lncrnas, n_diseases); graph 0 = the binary graph
    without test links, then the chunk graphs of every version with a positive weight.
    used_train_pair_mask (n_train_pairs,): training pairs with at least one version (the others are not used).
    graph_indices_by_version (n_used_train_pairs, n_scenarios): the graph a used pair reads in each version (0 = the
    version is not available to the pair). version_probabilities (n_used_train_pairs, n_scenarios).
    version_weights (n_scenarios,), and their inputs ancestor_closure_share (rho) and unlinked_lncrna_share (s)."""
    graph_adjacencies: list
    used_train_pair_mask: np.ndarray
    graph_indices_by_version: np.ndarray
    version_probabilities: np.ndarray
    version_weights: tuple
    ancestor_closure_share: float
    unlinked_lncrna_share: float


def build_removal_units(lncrna_disease_adjacency, disease_names, disease_ontology_graph, disease_ancestor_matrix):
    disease_family_groups = disease_ontology.build_disease_family_groups(lncrna_disease_adjacency, disease_names,
                                                                         disease_ontology_graph)
    return RemovalUnits(
        positive_cell_indices=np.argwhere(lncrna_disease_adjacency > 0),
        family_group_lncrna_indices=np.array([group[0][0] for group in disease_family_groups], dtype=np.int64),
        family_group_cell_indices=np.array([cell for group in disease_family_groups for cell in group],
                                           dtype=np.int64).reshape(-1, 2),
        cell_family_group_indices=np.repeat(np.arange(len(disease_family_groups)),
                                            [len(group) for group in disease_family_groups]),
        leaf_cell_indices=np.argwhere((lncrna_disease_adjacency > 0) &
                                      ((lncrna_disease_adjacency @ disease_ancestor_matrix) == 0)))


def draw_chunk_uniforms(removal_units, n_lncrnas, n_train_pairs, cross_fit_seed):
    rng = np.random.default_rng(cross_fit_seed)
    return ChunkUniforms(
        lncrna_scenario_uniforms=rng.random(n_lncrnas),
        lncrna_row_chunk_uniforms=rng.random(n_lncrnas),
        positive_cell_chunk_uniforms=rng.random(len(removal_units.positive_cell_indices)),
        family_group_chunk_uniforms=rng.random(len(removal_units.family_group_lncrna_indices)),
        leaf_cell_chunk_uniforms=rng.random(len(removal_units.leaf_cell_indices)),
        train_pair_chunk_uniforms=rng.random(n_train_pairs))


def _compute_chunk_indices(uniforms, n_chunks):
    return np.minimum((uniforms * n_chunks).astype(np.int64), n_chunks - 1)


def _assign_scenario_indices(lncrna_scenario_uniforms, scenario_probabilities):
    """One scenario index per lncRNA by inverse CDF (zero-probability scenarios are never assigned)."""
    probabilities = np.asarray(scenario_probabilities, dtype=float)
    possible_scenario_indices = np.flatnonzero(probabilities > 0)
    cumulative_probabilities = np.cumsum(probabilities[possible_scenario_indices] /
                                         probabilities[possible_scenario_indices].sum())
    cumulative_probabilities[-1] = 1.0
    return possible_scenario_indices[np.minimum(
        np.searchsorted(cumulative_probabilities, lncrna_scenario_uniforms, side="right"),
        len(possible_scenario_indices) - 1)]


def build_chunk_graphs(lncrna_disease_adjacency, train_pairs, train_labels, removal_units, chunk_uniforms,
                       scenario_probabilities, n_chunks, disease_ancestor_matrix, chunk_indices=None):
    """[(adjacency_without_chunk (n_lncrnas, n_diseases), used_pair_mask (n_train_pairs,))] for the n_chunks chunks, or
    only for chunk_indices; scenario_probabilities = scenario mixture: each lncRNA gets one scenario (one-hot in the
    cross-fitting plan; a mixture in the structured VGAE masks of graph 0).

    A positive pair belongs to the chunk whose graph lost its link (at most one chunk; leaf ancestors that remaining
    leaves still support are in none and are not used). A negative follows its lncRNA's chunk in a row-scenario row,
    otherwise its own random chunk; in a leaf-scenario row it is not used where it sits below a remaining leaf, or (labels
    not closed under the ontology) is an unlabelled ancestor of one."""
    n_lncrnas = lncrna_disease_adjacency.shape[0]
    train_lncrna_indices, train_disease_indices = train_pairs[:, 0], train_pairs[:, 1] - n_lncrnas
    lncrna_scenario_indices = _assign_scenario_indices(chunk_uniforms.lncrna_scenario_uniforms, scenario_probabilities)
    row_scenario_lncrna_mask = lncrna_scenario_indices == ROW_SCENARIO_INDEX
    leaf_scenario_lncrna_mask = lncrna_scenario_indices == LEAF_SCENARIO_INDEX
    lncrna_row_chunks = _compute_chunk_indices(chunk_uniforms.lncrna_row_chunk_uniforms, n_chunks)
    pair_or_family_cell_chunks = -np.ones(lncrna_disease_adjacency.shape, dtype=np.int64)
    positive_cell_indices = removal_units.positive_cell_indices
    pair_scenario_cell_mask = lncrna_scenario_indices[positive_cell_indices[:, 0]] == PAIR_SCENARIO_INDEX
    pair_or_family_cell_chunks[positive_cell_indices[pair_scenario_cell_mask, 0], positive_cell_indices[pair_scenario_cell_mask, 1]] = \
        _compute_chunk_indices(chunk_uniforms.positive_cell_chunk_uniforms[pair_scenario_cell_mask], n_chunks)
    family_scenario_cell_mask = (lncrna_scenario_indices[removal_units.family_group_lncrna_indices] ==
                                 FAMILY_SCENARIO_INDEX)[removal_units.cell_family_group_indices]
    family_scenario_cell_indices = removal_units.family_group_cell_indices[family_scenario_cell_mask]
    pair_or_family_cell_chunks[family_scenario_cell_indices[:, 0], family_scenario_cell_indices[:, 1]] = _compute_chunk_indices(
        chunk_uniforms.family_group_chunk_uniforms, n_chunks)[
        removal_units.cell_family_group_indices[family_scenario_cell_mask]]
    leaf_scenario_leaf_mask = leaf_scenario_lncrna_mask[removal_units.leaf_cell_indices[:, 0]]
    leaf_scenario_leaf_cell_indices = removal_units.leaf_cell_indices[leaf_scenario_leaf_mask]
    leaf_chunks = _compute_chunk_indices(chunk_uniforms.leaf_cell_chunk_uniforms[leaf_scenario_leaf_mask], n_chunks)
    negative_pair_chunks = np.where(row_scenario_lncrna_mask[train_lncrna_indices],
                                    lncrna_row_chunks[train_lncrna_indices],
                                    _compute_chunk_indices(chunk_uniforms.train_pair_chunk_uniforms, n_chunks))
    positive_pair_mask = train_labels == 1
    chunk_graphs = []
    for chunk_index in (range(n_chunks) if chunk_indices is None else chunk_indices):
        adjacency_without_chunk = lncrna_disease_adjacency.copy()
        adjacency_without_chunk[row_scenario_lncrna_mask & (lncrna_row_chunks == chunk_index)] = 0
        adjacency_without_chunk[pair_or_family_cell_chunks == chunk_index] = 0
        excluded_negative_cell_mask = None
        if leaf_scenario_lncrna_mask.any():
            kept_leaf_adjacency = np.zeros(lncrna_disease_adjacency.shape)
            kept_leaf_cell_indices = leaf_scenario_leaf_cell_indices[leaf_chunks != chunk_index]
            kept_leaf_adjacency[kept_leaf_cell_indices[:, 0], kept_leaf_cell_indices[:, 1]] = 1.0
            kept_leaf_ancestor_mask = (kept_leaf_adjacency @ disease_ancestor_matrix) > 0
            # kept leaves and their labelled ancestors stay
            adjacency_without_chunk[leaf_scenario_lncrna_mask] = (
                np.maximum(kept_leaf_adjacency, kept_leaf_ancestor_mask) *
                (lncrna_disease_adjacency > 0))[leaf_scenario_lncrna_mask]
            excluded_negative_cell_mask = (((kept_leaf_adjacency @ disease_ancestor_matrix.T) > 0) |
                                           (kept_leaf_ancestor_mask & (lncrna_disease_adjacency == 0)))
        removed_cell_mask = (lncrna_disease_adjacency > 0) & (adjacency_without_chunk == 0)
        used_negative_mask = ~positive_pair_mask & (negative_pair_chunks == chunk_index)
        if excluded_negative_cell_mask is not None:
            used_negative_mask &= ~(leaf_scenario_lncrna_mask[train_lncrna_indices] &
                                    excluded_negative_cell_mask[train_lncrna_indices, train_disease_indices])
        chunk_graphs.append((adjacency_without_chunk, (positive_pair_mask & removed_cell_mask[
            train_lncrna_indices, train_disease_indices]) | used_negative_mask))
    return chunk_graphs


def compute_ancestor_closure_share(lncrna_disease_adjacency, disease_ancestor_matrix):
    """rho: share of the (lncRNA, Disease-Ontology ancestor of one of its positive diseases) cells that are positive."""
    positive_ancestor_mask = (lncrna_disease_adjacency @ disease_ancestor_matrix) > 0
    return float((positive_ancestor_mask & (lncrna_disease_adjacency > 0)).sum() / max(positive_ancestor_mask.sum(), 1))


def compute_unlinked_lncrna_share(lncrna_disease_adjacency):
    """s: share of all the graph's lncRNAs without a known lncRNA-disease link (cold-start lncRNAs), from the graph
    alone: the test pairs are not read."""
    return float((lncrna_disease_adjacency.sum(1) == 0).mean())


def compute_input_derived_version_weights(ancestor_closure_share, unlinked_lncrna_share,
                                          excluded_chunking_scenarios=()):
    """Version weights in CHUNKING_SCENARIOS order (pair, row, family, leaf), summing to 1. The scenarios named in
    excluded_chunking_scenarios get weight 0 and the others are renormalised (default: none excluded). When every kept
    scenario has weight 0 from rho and s (only pair kept where rho = 1), the kept scenarios share the weight evenly."""
    n_scenarios = len(config.CHUNKING_SCENARIOS)
    assert len(set(excluded_chunking_scenarios)) < n_scenarios, "at least one chunking scenario must be kept"
    version_weights = np.full(n_scenarios, 0.25)
    version_weights[PAIR_SCENARIO_INDEX] = 0.25 * (1 - ancestor_closure_share)
    version_weights[LEAF_SCENARIO_INDEX] = 0.25 * (1 + ancestor_closure_share)
    version_weights = ((1 - unlinked_lncrna_share) * version_weights +
                       unlinked_lncrna_share * np.eye(n_scenarios)[ROW_SCENARIO_INDEX])
    for scenario_name in excluded_chunking_scenarios:
        version_weights[config.CHUNKING_SCENARIOS.index(scenario_name)] = 0.0
    if version_weights.sum() == 0:
        version_weights = np.array([float(scenario_name not in excluded_chunking_scenarios)
                                    for scenario_name in config.CHUNKING_SCENARIOS])
    return tuple(float(weight) for weight in version_weights / version_weights.sum())


def compute_equal_version_weights(excluded_chunking_scenarios=()):
    """Version weights in CHUNKING_SCENARIOS order, summing to 1: every scenario not in excluded_chunking_scenarios
    weighs the same, whatever rho and s (ablation of the input-derived weights)."""
    assert len(set(excluded_chunking_scenarios)) < len(config.CHUNKING_SCENARIOS), \
        "at least one chunking scenario must be kept"
    kept_scenario_mask = np.array([scenario_name not in excluded_chunking_scenarios
                                   for scenario_name in config.CHUNKING_SCENARIOS], dtype=float)
    return tuple(float(weight) for weight in kept_scenario_mask / kept_scenario_mask.sum())


def build_cross_fitting_plan(lncrna_disease_adjacency, train_pairs, train_labels, disease_names,
                             disease_ontology_graph, disease_ancestor_matrix, cross_fit_seed,
                             excluded_chunking_scenarios=(), n_chunks=config.N_CROSS_FIT_CHUNKS,
                             use_input_derived_version_weights=True):
    """CrossFittingPlan of a binary lncRNA-disease graph (the graph without test links) and its training pairs
    (node ids, (n_train_pairs, 2)) with labels (n_train_pairs,); excluded_chunking_scenarios get no chunk graphs, and
    every other scenario is cut into n_chunks chunks. The version weights come from rho and s, or with
    use_input_derived_version_weights False are equal (the chunk graphs do not depend on the weights)."""
    ancestor_closure_share = compute_ancestor_closure_share(lncrna_disease_adjacency, disease_ancestor_matrix)
    unlinked_lncrna_share = compute_unlinked_lncrna_share(lncrna_disease_adjacency)
    version_weights = (compute_input_derived_version_weights(ancestor_closure_share, unlinked_lncrna_share,
                                                             excluded_chunking_scenarios)
                       if use_input_derived_version_weights
                       else compute_equal_version_weights(excluded_chunking_scenarios))
    removal_units = build_removal_units(lncrna_disease_adjacency, disease_names, disease_ontology_graph,
                                       disease_ancestor_matrix)
    chunk_uniforms = draw_chunk_uniforms(removal_units, lncrna_disease_adjacency.shape[0], len(train_pairs),
                                         cross_fit_seed)
    n_scenarios = len(config.CHUNKING_SCENARIOS)
    graph_adjacencies = [lncrna_disease_adjacency]
    all_graph_indices_by_version = np.zeros((len(train_pairs), n_scenarios), dtype=np.int64)
    for scenario_index, version_weight in enumerate(version_weights):
        if version_weight <= 0:
            continue
        one_scenario_probabilities = tuple(float(scenario_index == other_index) for other_index in range(n_scenarios))
        for adjacency_without_chunk, used_pair_mask in build_chunk_graphs(
                lncrna_disease_adjacency, train_pairs, train_labels, removal_units, chunk_uniforms,
                one_scenario_probabilities, n_chunks, disease_ancestor_matrix):
            if used_pair_mask.any():
                graph_adjacencies.append(adjacency_without_chunk)
                all_graph_indices_by_version[used_pair_mask, scenario_index] = len(graph_adjacencies) - 1
    weight_by_pair_and_version = np.asarray(version_weights)[None, :] * (all_graph_indices_by_version > 0)
    used_train_pair_mask = weight_by_pair_and_version.sum(1) > 0
    version_probabilities = (weight_by_pair_and_version[used_train_pair_mask] /
                             weight_by_pair_and_version[used_train_pair_mask].sum(1, keepdims=True))
    return CrossFittingPlan(graph_adjacencies=graph_adjacencies, used_train_pair_mask=used_train_pair_mask,
                            graph_indices_by_version=all_graph_indices_by_version[used_train_pair_mask],
                            version_probabilities=version_probabilities, version_weights=version_weights,
                            ancestor_closure_share=ancestor_closure_share,
                            unlinked_lncrna_share=unlinked_lncrna_share)


def build_plan_without_cross_fitting(lncrna_disease_adjacency, n_train_pairs, disease_ancestor_matrix):
    """CrossFittingPlan of the no-cross-fitting ablation: no chunk graphs, every training pair reads graph 0 (the binary
    graph without test links, where a positive training pair's own link is present) in one version of weight 1.
    rho and s are recorded only."""
    return CrossFittingPlan(graph_adjacencies=[lncrna_disease_adjacency],
                            used_train_pair_mask=np.ones(n_train_pairs, dtype=bool),
                            graph_indices_by_version=np.zeros((n_train_pairs, 1), dtype=np.int64),
                            version_probabilities=np.ones((n_train_pairs, 1)), version_weights=(1.0,),
                            ancestor_closure_share=compute_ancestor_closure_share(lncrna_disease_adjacency,
                                                                                  disease_ancestor_matrix),
                            unlinked_lncrna_share=compute_unlinked_lncrna_share(lncrna_disease_adjacency))


def build_plan_restricted_to_train_pairs(cross_fitting_plan, kept_train_pair_mask):
    """The plan with only the training pairs of kept_train_pair_mask (n_train_pairs,) used: same graphs and version
    weights, its per-pair rows (graph_indices_by_version, version_probabilities) cut to the kept used pairs. Read it
    for the pair classifier only: the scenario probabilities and chunk-graph weights of a plan come from its pairs."""
    import dataclasses
    kept_used_pair_mask = kept_train_pair_mask[cross_fitting_plan.used_train_pair_mask]
    return dataclasses.replace(
        cross_fitting_plan, used_train_pair_mask=cross_fitting_plan.used_train_pair_mask & kept_train_pair_mask,
        graph_indices_by_version=cross_fitting_plan.graph_indices_by_version[kept_used_pair_mask],
        version_probabilities=cross_fitting_plan.version_probabilities[kept_used_pair_mask])


def build_scenario_probabilities_by_graph(cross_fitting_plan):
    """[scenario probabilities (CHUNKING_SCENARIOS order) per graph of the plan]: graph 0 gets the version weights (the
    mixture the training pairs are shown in), a chunk graph the one-hot of the scenario it was cut by."""
    n_scenarios = len(config.CHUNKING_SCENARIOS)
    scenario_index_by_graph = {}
    for scenario_index in range(cross_fitting_plan.graph_indices_by_version.shape[1]):   # 1 without cross-fitting
        for graph_index in np.unique(cross_fitting_plan.graph_indices_by_version[:, scenario_index]):
            if graph_index > 0:
                scenario_index_by_graph[int(graph_index)] = scenario_index
    return [tuple(cross_fitting_plan.version_weights)] + [
        tuple(float(scenario_index_by_graph[graph_index] == other_index) for other_index in range(n_scenarios))
        for graph_index in range(1, len(cross_fitting_plan.graph_adjacencies))]


def compute_chunk_graph_weights(cross_fitting_plan):
    """(n_graphs,) float64, summing to 1: the weight of each graph of the plan for a pair outside every chunk (a test
    pair). Each scenario's version weight is split evenly over its chunk graphs, the mixture the training pairs are
    shown in; graph 0 gets 0."""
    chunk_graph_weights = np.zeros(len(cross_fitting_plan.graph_adjacencies))
    for scenario_index, version_weight in enumerate(cross_fitting_plan.version_weights):
        scenario_graph_indices = np.unique(cross_fitting_plan.graph_indices_by_version[:, scenario_index])
        scenario_graph_indices = scenario_graph_indices[scenario_graph_indices > 0]
        if len(scenario_graph_indices):
            chunk_graph_weights[scenario_graph_indices] = version_weight / len(scenario_graph_indices)
    return chunk_graph_weights / chunk_graph_weights.sum()


def compute_all_graph_weights(cross_fitting_plan):
    """(n_graphs,) float64, summing to 1: graph 0 weighs 1 / n_graphs, the chunk graphs share the rest in the
    proportions of compute_chunk_graph_weights."""
    n_graphs = len(cross_fitting_plan.graph_adjacencies)
    all_graph_weights = compute_chunk_graph_weights(cross_fitting_plan) * (n_graphs - 1) / n_graphs
    all_graph_weights[0] = 1.0 / n_graphs
    return all_graph_weights
