"""Cross-fitted node embeddings: one node-embedding model (masked VGAE, masked GAE, unmasked VGAE, structured-mask VGAE or
GraphMAE, config.NODE_EMBEDDING_MODELS) per graph of the cross-fitting plan.

Graph 0 is the graph without test links; every other graph is a chunk graph, whose lncRNA-disease block (and the lncRNA
PBPA / GIP and disease GIP similarities computed from it) replaces graph 0's. All models of a fold use the same seed.
Separately trained models have unrelated bases, so each chunk graph's embeddings are rotated onto graph 0's (orthogonal
Procrustes: one global rotation, no labels). A training pair reads the embeddings of the graph its drawn version uses; a
test pair reads graph 0's or, with config.TEST_NODE_EMBEDDING_SOURCES "chunk_graph_mean" / "all_graph_mean", the
weighted mean of the rotated chunk-graph embeddings / of every graph's (compute_weighted_mean_node_embeddings).
"""
import contextlib
import dataclasses
import hashlib
import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

import chunk_cross_fitting
import config
import graphmae_without_dgl
import masked_vgae
import seeds
import similarities

GRAPHMAE_SETTING_NAMES = ("EMBEDDING_DIM", "GRAPHMAE_N_LAYERS", "GRAPHMAE_N_HEADS", "GRAPHMAE_N_OUTPUT_HEADS",
                          "GRAPHMAE_ACTIVATION", "GRAPHMAE_FEATURE_DROPOUT_RATE", "GRAPHMAE_ATTENTION_DROPOUT_RATE",
                          "GRAPHMAE_NEGATIVE_SLOPE", "GRAPHMAE_MASK_RATE", "GRAPHMAE_REPLACE_RATE",
                          "GRAPHMAE_COSINE_ERROR_EXPONENT", "GRAPHMAE_LEARNING_RATE", "GRAPHMAE_WEIGHT_DECAY",
                          "GRAPHMAE_EPOCHS")


def assemble_heterogeneous_adjacency(lncrna_similarity, disease_similarity, mirna_similarity, lncrna_disease_adjacency,
                                     lncrna_mirna_adjacency, mirna_disease_adjacency):
    """(n_nodes, n_nodes) [[lncRNA-lncRNA, lncRNA-disease, lncRNA-miRNA], [disease-lncRNA, disease-disease,
    disease-miRNA], [miRNA-lncRNA, miRNA-disease, miRNA-miRNA]], nodes ordered lncRNAs, diseases, miRNAs."""
    n_lncrnas, n_diseases, n_mirnas = lncrna_similarity.shape[0], disease_similarity.shape[0], mirna_similarity.shape[0]
    lncrna_nodes = slice(0, n_lncrnas)
    disease_nodes = slice(n_lncrnas, n_lncrnas + n_diseases)
    mirna_nodes = slice(n_lncrnas + n_diseases, n_lncrnas + n_diseases + n_mirnas)
    heterogeneous_adjacency = np.zeros((n_lncrnas + n_diseases + n_mirnas, n_lncrnas + n_diseases + n_mirnas))
    heterogeneous_adjacency[lncrna_nodes, disease_nodes] = lncrna_disease_adjacency
    heterogeneous_adjacency[disease_nodes, lncrna_nodes] = lncrna_disease_adjacency.T
    heterogeneous_adjacency[lncrna_nodes, mirna_nodes] = lncrna_mirna_adjacency
    heterogeneous_adjacency[mirna_nodes, lncrna_nodes] = lncrna_mirna_adjacency.T
    heterogeneous_adjacency[disease_nodes, mirna_nodes] = mirna_disease_adjacency.T
    heterogeneous_adjacency[mirna_nodes, disease_nodes] = mirna_disease_adjacency
    heterogeneous_adjacency[lncrna_nodes, lncrna_nodes] = lncrna_similarity
    heterogeneous_adjacency[disease_nodes, disease_nodes] = disease_similarity
    heterogeneous_adjacency[mirna_nodes, mirna_nodes] = mirna_similarity
    return heterogeneous_adjacency


@dataclass
class DiseaseOntologyContext:
    """Split-level inputs of the structured masks: disease names (column order), Disease Ontology graph and disease
    ancestor matrix (n_diseases, n_diseases)."""
    disease_names: list
    disease_ontology_graph: object
    disease_ancestor_matrix: np.ndarray


def build_fused_heterogeneous_adjacency(graph):
    """(n_nodes, n_nodes) heterogeneous adjacency of the graph whose similarity blocks are the fused views (PBPA + GIP,
    semantic + GIP, functional + GIP)."""
    return assemble_heterogeneous_adjacency(
        similarities.fuse_similarities(graph.lncrna_pbpa_similarity, graph.lncrna_gip_similarity),
        similarities.fuse_similarities(graph.disease_semantic_similarity, graph.disease_gip_similarity),
        similarities.fuse_similarities(graph.mirna_functional_similarity, graph.mirna_gip_similarity),
        graph.lncrna_disease_adjacency, graph.lncrna_mirna_adjacency, graph.mirna_disease_adjacency)


def train_structured_masked_vgae(graph, scenario_probabilities, ontology_context, vgae_seed, device="cpu"):
    """MaskedVGAE trained on the graph with masks shaped like its chunking scenario. Every epoch a fresh
    1/N_CROSS_FIT_CHUNKS share of the graph's removal units (chunk 0 of a chunking drawn anew with
    chunk_cross_fitting.build_chunk_graphs and scenario_probabilities: cells, lncRNA rows, (lncRNA, disease family)
    groups or Disease-Ontology leaves with the ancestors no remaining leaf supports) leaves the input; the input's lncRNA
    PBPA (vectorised) and GIP and disease GIP similarities are recomputed without those links, and the loss
    reconstructs them with the non-edges of the association blocks. lncRNA-miRNA and miRNA-disease links are never
    hidden. Same architecture, settings and seed as masked_vgae.train_masked_vgae; only the masks differ. Trained on
    device (the masks are drawn on the CPU, the initial weights too)."""
    binary_adjacency = (graph.lncrna_disease_adjacency > 0).astype(float)
    n_lncrnas, n_diseases = binary_adjacency.shape
    n_mirnas = graph.mirna_disease_adjacency.shape[0]
    removal_units = chunk_cross_fitting.build_removal_units(
        binary_adjacency, ontology_context.disease_names, ontology_context.disease_ontology_graph,
        ontology_context.disease_ancestor_matrix)
    no_pairs, no_labels = np.zeros((0, 2), dtype=np.int64), np.zeros(0)
    full_adjacency = torch.as_tensor(build_fused_heterogeneous_adjacency(graph), dtype=torch.float32, device=device)
    association_block_mask = torch.as_tensor(masked_vgae.build_association_block_mask(n_lncrnas, n_diseases, n_mirnas),
                                             device=device)
    torch.manual_seed(vgae_seed)
    model = masked_vgae.MaskedVGAE(full_adjacency.shape[1], config.VGAE_HIDDEN_DIM, config.EMBEDDING_DIM).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.VGAE_LEARNING_RATE)
    for epoch_index in range(config.VGAE_EPOCHS):
        chunk_uniforms = chunk_cross_fitting.draw_chunk_uniforms(
            removal_units, n_lncrnas, 0, seeds.compute_structured_mask_seed(vgae_seed, epoch_index))
        [(adjacency_without_units, _)] = chunk_cross_fitting.build_chunk_graphs(
            binary_adjacency, no_pairs, no_labels, removal_units, chunk_uniforms, scenario_probabilities,
            config.N_CROSS_FIT_CHUNKS, ontology_context.disease_ancestor_matrix, chunk_indices=[0])
        hidden_cell_indices = np.argwhere((binary_adjacency > 0) & (adjacency_without_units == 0))
        if len(hidden_cell_indices) == 0:
            continue
        lncrna_gip_similarity, disease_gip_similarity = similarities.compute_lncrna_disease_gip_similarities(
            adjacency_without_units)
        masked_graph = dataclasses.replace(
            graph, lncrna_disease_adjacency=adjacency_without_units,
            lncrna_pbpa_similarity=similarities.compute_vectorized_pbpa_similarity(graph.disease_semantic_similarity,
                                                                                   adjacency_without_units),
            lncrna_gip_similarity=lncrna_gip_similarity, disease_gip_similarity=disease_gip_similarity)
        masked_input_adjacency = torch.as_tensor(build_fused_heterogeneous_adjacency(masked_graph), dtype=torch.float32,
                                                 device=device)
        hidden_lncrna_node_ids = torch.as_tensor(hidden_cell_indices[:, 0], device=device)
        hidden_disease_node_ids = torch.as_tensor(hidden_cell_indices[:, 1] + n_lncrnas, device=device)
        scored_mask = association_block_mask & (full_adjacency < 0.5)
        scored_mask[hidden_lncrna_node_ids, hidden_disease_node_ids] = True
        scored_mask[hidden_disease_node_ids, hidden_lncrna_node_ids] = True
        model.train()
        optimizer.zero_grad()
        edge_logits, mu, log_var = model(masked_input_adjacency)
        targets = full_adjacency[scored_mask]
        n_positive_targets = targets.sum()
        reconstruction_loss = F.binary_cross_entropy_with_logits(
            edge_logits[scored_mask], targets, pos_weight=(targets.numel() - n_positive_targets) / n_positive_targets)
        kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp()) / full_adjacency.shape[0]
        (reconstruction_loss + config.VGAE_KL_WEIGHT * kl_loss).backward()
        optimizer.step()
    return model


@contextlib.contextmanager
def _enforce_deterministic_cuda_algorithms(device):
    """On CUDA, torch.use_deterministic_algorithms(True, warn_only=True) while the block runs (an operation without a
    deterministic CUDA kernel warns in the job's log); on other devices nothing changes."""
    if torch.device(device).type != "cuda":
        yield
        return
    previous_mode = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(previous_mode, warn_only=previous_warn_only)


def compute_graph_node_embeddings(graph, node_embedding_model, embedding_model_seed, scenario_probabilities=None,
                                  ontology_context=None, embedding_dim=config.EMBEDDING_DIM,
                                  device=config.EMBEDDING_DEVICE, mask_edge_rate=config.MASK_EDGE_RATE,
                                  mask_row_rate=config.MASK_ROW_RATE, vgae_encoder=config.VGAE_ENCODER):
    """(n_nodes, embedding_dim) float32 tensor: column-standardised embeddings of the graph by node_embedding_model
    ("masked_vgae", "masked_gae", "unmasked_vgae", "structured_masked_vgae" or "graphmae"), trained on the heterogeneous adjacency
    whose similarity blocks are the fused views (PBPA + GIP, semantic + GIP, functional + GIP). The structured-mask VGAE
    also needs the graph's scenario_probabilities and the split's ontology_context (DiseaseOntologyContext). Only the
    masked VGAE, the masked GAE and GraphMAE take another embedding_dim than EMBEDDING_DIM, and only the masked VGAE and
    GAE (config.MASKED_AUTOENCODER_MODELS) other mask rates than MASK_EDGE_RATE and MASK_ROW_RATE and another
    vgae_encoder than VGAE_ENCODER (config.VGAE_ENCODERS). The model is trained on device; the embeddings are returned
    on the CPU."""
    assert node_embedding_model in config.MASKED_AUTOENCODER_MODELS + ("graphmae",) or embedding_dim == config.EMBEDDING_DIM
    assert node_embedding_model in config.MASKED_AUTOENCODER_MODELS or (mask_edge_rate, mask_row_rate, vgae_encoder) == (
        config.MASK_EDGE_RATE, config.MASK_ROW_RATE, config.VGAE_ENCODER)
    n_lncrnas, n_diseases = graph.lncrna_disease_adjacency.shape
    n_mirnas = graph.mirna_disease_adjacency.shape[0]
    heterogeneous_adjacency = build_fused_heterogeneous_adjacency(graph)
    with _enforce_deterministic_cuda_algorithms(device):
        if node_embedding_model == "structured_masked_vgae":
            model = train_structured_masked_vgae(graph, scenario_probabilities, ontology_context, embedding_model_seed,
                                                 device)
            node_embeddings = masked_vgae.compute_node_embeddings(model, heterogeneous_adjacency)
        elif node_embedding_model in ("masked_vgae", "masked_gae", "unmasked_vgae"):
            model = masked_vgae.train_masked_vgae(heterogeneous_adjacency, n_lncrnas, n_diseases, n_mirnas,
                                                  embedding_model_seed, embedding_dim, device,
                                                  use_input_masking=node_embedding_model != "unmasked_vgae",
                                                  mask_edge_rate=mask_edge_rate, mask_row_rate=mask_row_rate,
                                                  vgae_encoder=vgae_encoder,
                                                  is_variational=node_embedding_model != "masked_gae")
            node_embeddings = masked_vgae.compute_node_embeddings(model, heterogeneous_adjacency)
        elif node_embedding_model == "graphmae":
            model = graphmae_without_dgl.train_graphmae(heterogeneous_adjacency, n_lncrnas, n_diseases, n_mirnas,
                                                        embedding_model_seed, embedding_dim, device)
            node_embeddings = graphmae_without_dgl.compute_graphmae_node_embeddings(
                model, heterogeneous_adjacency, n_lncrnas, n_diseases, n_mirnas)
        else:
            raise ValueError(f"unknown node embedding model {node_embedding_model}")
    return torch.tensor(masked_vgae.standardize_columns(node_embeddings).astype(np.float32))


def _compute_embedding_model_seed(node_embedding_model, fold_index, seed_index):
    if node_embedding_model in ("masked_vgae", "masked_gae", "unmasked_vgae", "structured_masked_vgae"):
        return seeds.compute_vgae_seed(fold_index, seed_index)
    return seeds.compute_graphmae_seed(fold_index, seed_index)


def load_or_compute_graph_node_embeddings(graph, fold_index, seed_index, node_embedding_model="masked_vgae",
                                          scenario_probabilities=None, ontology_context=None,
                                          embedding_dim=config.EMBEDDING_DIM, device=config.EMBEDDING_DEVICE,
                                          mask_edge_rate=config.MASK_EDGE_RATE, mask_row_rate=config.MASK_ROW_RATE,
                                          cache_run_label=None, vgae_encoder=config.VGAE_ENCODER):
    """compute_graph_node_embeddings, cached on disk under CACHE_DIR/node_embeddings/. The file name holds a hash of
    every input of the model (the adjacencies and the fixed similarities; PBPA and GIP follow from the lncRNA-disease
    block), of its seed, for GraphMAE of its settings and for the structured-mask VGAE of the graph's scenario
    probabilities, so runs that train the same model on the same graph share it. Another embedding_dim than
    EMBEDDING_DIM, other mask rates than MASK_EDGE_RATE and MASK_ROW_RATE and another encoder than VGAE_ENCODER (of the
    masked VGAE or GAE), and another device type than the CPU enter the hash and the file name
    (<model>_embedding_dim<d>_mask_edge_rate<r>_mask_row_rate<r>_<encoder>_encoder_cuda_...), so embeddings trained on a
    GPU never mix with CPU ones; the defaults keep the names of the existing caches. cache_run_label names the run in
    the file name in place of fold<k> (the case study's full graph has no fold); the seeds still come from
    fold_index."""
    assert node_embedding_model in config.MASKED_AUTOENCODER_MODELS or (mask_edge_rate, mask_row_rate, vgae_encoder) == (
        config.MASK_EDGE_RATE, config.MASK_ROW_RATE, config.VGAE_ENCODER), \
        f"{node_embedding_model} has no mask rates and no other encoder"
    embedding_model_seed = _compute_embedding_model_seed(node_embedding_model, fold_index, seed_index)
    graph_hash = hashlib.sha1()
    for matrix in (graph.lncrna_disease_adjacency, graph.lncrna_mirna_adjacency, graph.mirna_disease_adjacency,
                   graph.disease_semantic_similarity, graph.mirna_functional_similarity, graph.mirna_gip_similarity):
        graph_hash.update(np.ascontiguousarray(matrix, dtype=np.float64).tobytes())
    model_name = (node_embedding_model if embedding_dim == config.EMBEDDING_DIM
                  else f"{node_embedding_model}_embedding_dim{embedding_dim}")
    if node_embedding_model in config.MASKED_AUTOENCODER_MODELS:
        # the masked VGAE's seed text is "vgae_seed", the masked GAE's "masked_gae_seed" (the names of the existing
        # caches); the settings that differ from the defaults follow, for both, in the same order
        graph_hash.update(f"{'vgae' if node_embedding_model == 'masked_vgae' else 'masked_gae'}_seed"
                          f"{embedding_model_seed}".encode())
        if embedding_dim != config.EMBEDDING_DIM:
            graph_hash.update(f"embedding_dim{embedding_dim}".encode())
        if mask_edge_rate != config.MASK_EDGE_RATE:
            graph_hash.update(f"mask_edge_rate{mask_edge_rate!r}".encode())
            model_name = f"{model_name}_mask_edge_rate{mask_edge_rate:g}"
        if mask_row_rate != config.MASK_ROW_RATE:
            graph_hash.update(f"mask_row_rate{mask_row_rate!r}".encode())
            model_name = f"{model_name}_mask_row_rate{mask_row_rate:g}"
        if vgae_encoder != config.VGAE_ENCODER:
            graph_hash.update(f"vgae_encoder{vgae_encoder}".encode())
            model_name = f"{model_name}_{vgae_encoder}_encoder"
    elif node_embedding_model == "unmasked_vgae":
        graph_hash.update(f"unmasked_vgae_seed{embedding_model_seed}".encode())
    elif node_embedding_model == "structured_masked_vgae":
        graph_hash.update(f"structured_vgae_seed{embedding_model_seed}".encode())
        graph_hash.update(repr([round(probability, 12) for probability in scenario_probabilities]).encode())
    else:
        graph_hash.update(f"graphmae_seed{embedding_model_seed}".encode())
        graph_hash.update(repr([embedding_dim if setting_name == "EMBEDDING_DIM" else getattr(config, setting_name)
                                for setting_name in GRAPHMAE_SETTING_NAMES]).encode())
    device_type = torch.device(device).type
    if device_type != "cpu":
        graph_hash.update(f"device{device_type}".encode())
        model_name = f"{model_name}_{device_type}"
    run_label = cache_run_label if cache_run_label is not None else f"fold{fold_index + 1}"
    cache_path = (f"{config.CACHE_DIR}/node_embeddings/{model_name}_seed{seed_index}_{run_label}_"
                  f"{graph_hash.hexdigest()}.npy")
    if os.path.exists(cache_path):
        return torch.tensor(np.load(cache_path))
    node_embeddings = compute_graph_node_embeddings(graph, node_embedding_model, embedding_model_seed,
                                                    scenario_probabilities, ontology_context, embedding_dim, device,
                                                    mask_edge_rate, mask_row_rate, vgae_encoder)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    partial_path = f"{cache_path[:-4]}.{os.getpid()}.partial.npy"
    np.save(partial_path, node_embeddings.numpy())
    os.replace(partial_path, cache_path)
    return node_embeddings


def build_graph_without_chunk(graph, adjacency_without_chunk):
    """The graph with its lncRNA-disease block replaced by a chunk graph's, PBPA and GIP recomputed from it."""
    lncrna_gip_similarity, disease_gip_similarity = similarities.compute_lncrna_disease_gip_similarities(
        adjacency_without_chunk)
    return dataclasses.replace(
        graph, lncrna_disease_adjacency=adjacency_without_chunk,
        lncrna_pbpa_similarity=similarities.compute_pbpa_similarity(graph.disease_semantic_similarity,
                                                                    adjacency_without_chunk),
        lncrna_gip_similarity=lncrna_gip_similarity, disease_gip_similarity=disease_gip_similarity)


def _compute_procrustes_rotation(source_embeddings, target_embeddings):
    """(dim, dim) float64 orthogonal R minimising || source R - target ||_F."""
    left_vectors, _, right_vectors_transposed = torch.linalg.svd(source_embeddings.T.double() @
                                                                 target_embeddings.double())
    return left_vectors @ right_vectors_transposed


def compute_cross_fitted_node_embeddings(graph_without_test_links, graph_adjacencies, fold_index, seed_index,
                                         node_embedding_model="masked_vgae", scenario_probabilities_by_graph=None,
                                         ontology_context=None, embedding_dim=config.EMBEDDING_DIM,
                                         mask_edge_rate=config.MASK_EDGE_RATE, mask_row_rate=config.MASK_ROW_RATE,
                                         cache_run_label=None, vgae_encoder=config.VGAE_ENCODER):
    """(n_graphs, n_nodes, embedding_dim) float32 tensor: the node_embedding_model embeddings of every graph of the
    cross-fitting plan (graph_adjacencies[0] = the binary lncRNA-disease block of graph_without_test_links), each chunk
    graph's rotated onto graph 0's. Identical graphs (with the same scenario probabilities) share one model. The
    structured-mask VGAE needs scenario_probabilities_by_graph (chunk_cross_fitting.build_scenario_probabilities_by_graph)
    and ontology_context; mask_edge_rate, mask_row_rate and vgae_encoder are the masked VGAE's or GAE's; cache_run_label as in
    load_or_compute_graph_node_embeddings."""
    embeddings_by_graph_key = {}
    aligned_embeddings_by_graph = []
    for graph_index, adjacency in enumerate(graph_adjacencies):
        scenario_probabilities = (scenario_probabilities_by_graph[graph_index]
                                  if node_embedding_model == "structured_masked_vgae" else None)
        graph_key = (adjacency.astype(np.uint8).tobytes(), scenario_probabilities)
        if graph_key not in embeddings_by_graph_key:
            graph = (graph_without_test_links if graph_index == 0
                     else build_graph_without_chunk(graph_without_test_links, adjacency))
            embeddings_by_graph_key[graph_key] = load_or_compute_graph_node_embeddings(
                graph, fold_index, seed_index, node_embedding_model, scenario_probabilities, ontology_context,
                embedding_dim, mask_edge_rate=mask_edge_rate, mask_row_rate=mask_row_rate,
                cache_run_label=cache_run_label, vgae_encoder=vgae_encoder)
        node_embeddings = embeddings_by_graph_key[graph_key]
        if graph_index > 0:
            rotation = _compute_procrustes_rotation(node_embeddings, aligned_embeddings_by_graph[0])
            node_embeddings = (node_embeddings.double() @ rotation).float()
        aligned_embeddings_by_graph.append(node_embeddings)
    return torch.stack(aligned_embeddings_by_graph)


def compute_weighted_mean_node_embeddings(node_embeddings_by_graph, graph_weights):
    """(n_nodes, embedding_dim) float32 tensor: the graph_weights-weighted mean (computed in float64) of the rotated
    embeddings of node_embeddings_by_graph (n_graphs, n_nodes, embedding_dim); graph_weights (n_graphs,), summing to 1,
    from chunk_cross_fitting.compute_chunk_graph_weights (0 for graph 0) or compute_all_graph_weights."""
    graph_weights_tensor = torch.tensor(graph_weights, dtype=torch.float64)[:, None, None]
    return (graph_weights_tensor * node_embeddings_by_graph.double()).sum(0).float()
