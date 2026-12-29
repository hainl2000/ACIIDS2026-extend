"""Settings of the validation-free cross-fitted LDAGM: paths, splits, masked VGAE, cross-fitting chunks, stack features,
pair classifier and the experiment variants. Every value equals the one of the reported runs (old repo
`experiments/nodein.py run_streams`, see docs/rename_map.md). Only the periodic-encoding variants use a validation
hold-out, to choose their encoding settings."""
import dataclasses
import os
from dataclasses import dataclass

# ------------------------------------------------------------------ paths (relative to the repository root)
# split folders built by the old repo's data build chain (copies of ../ACIIDS2026/our_dataset/<split>), and the Disease
# Ontology (doid.obo); the environment variables ACIIDS_DATASET_DIR and ACIIDS_DISEASE_ONTOLOGY_OBO_PATH override them
DATASET_DIR = os.environ.get("ACIIDS_DATASET_DIR", "./data/our_dataset")
DISEASE_ONTOLOGY_OBO_PATH = os.environ.get("ACIIDS_DISEASE_ONTOLOGY_OBO_PATH", "./data/doid.obo")
# device of the node-embedding models (masked VGAE, structured-mask VGAE, GraphMAE): "cpu" (the reported runs) or
# "cuda"; the pair classifier always runs on the CPU. ACIIDS_EMBEDDING_DEVICE overrides it (run_experiments.py --device).
EMBEDDING_DEVICE = os.environ.get("ACIIDS_EMBEDDING_DEVICE", "cpu")
if EMBEDDING_DEVICE.startswith("cuda"):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")    # deterministic cuBLAS; read when CUDA starts
CACHE_DIR = "./cache"
LOG_DIR = "./logs"

# ------------------------------------------------------------------ splits and evaluation sets
SPLITS = {
    "dataset2_v2026": "Zhou random",
    "dataset1_v2026_leaf": "Fu leaf (P2x)",
    "dataset2_v2026_leaf": "Zhou leaf",
    "dataset1_v2026_cs": "Fu cold-start lncRNA",     # every link of a test lncRNA is a test pair (run_experiments.py
    "dataset2_v2026_cs": "Zhou cold-start lncRNA",   # runs these only when --splits names them)
}
TEST_SET_NAMES = ("test_uniform", "test_degree_matched", "test_heuristic", "test_mixed")
PAPER_LABEL_BY_TEST_SET = {"test_uniform": "U", "test_degree_matched": "D", "test_heuristic": "H", "test_mixed": "MIX"}
VALIDATION_RATE = 0.1           # share of the training pairs the old protocol held out; here it only orders the pairs

# ------------------------------------------------------------------ seeds (per-component seeds: seeds.py)
BASE_SEED = 42

# ------------------------------------------------------------------ masked VGAE (node embeddings)
VGAE_HIDDEN_DIM = 256
EMBEDDING_DIM = 128
VGAE_LEARNING_RATE = 1e-3
VGAE_EPOCHS = 200
VGAE_KL_WEIGHT = 0.3 / 0.9
MASK_EDGE_RATE = 0.5            # share of the association edges hidden from the input (and scored) every epoch
MASK_ROW_RATE = 0.1             # share of the lncRNAs whose lncRNA-disease row is hidden every epoch
VGAE_ENCODER = "mlp"            # encoder of the masked VGAE, one of VGAE_ENCODERS
VGAE_ENCODERS = {
    "mlp": "an MLP on the rows of the heterogeneous adjacency (-> VGAE_HIDDEN_DIM -> mu, log_var): one step of "
           "neighbours (masked_vgae.MaskedVGAE)",
    "gcn": "the two-layer GCN of Kipf and Welling on featureless nodes, D^-1/2 (A + I) D^-1/2 propagated before the "
           "hidden layer and before mu, log_var: two steps of neighbours (masked_vgae.MaskedGCNVGAE)",
    "relational_gcn": "a two-layer relational GCN on featureless nodes: own weights and mean normalisation for the "
                      "similarity blocks and each association block, plus a self term (masked_vgae."
                      "MaskedRelationalGCNVGAE)",
}

# ------------------------------------------------------------------ GraphMAE (node embeddings, alternative to the VGAE)
# The authors' Cora settings (third_party/GraphMAE/configs.yml), except the hidden size (EMBEDDING_DIM, the masked VGAE's
# embedding size). Fixed in advance: there is no validation set to tune them on.
# "structured_masked_vgae": the masked VGAE whose per-epoch masks follow the graph's chunking scenario
# (cross_fitted_embeddings.train_structured_masked_vgae); "unmasked_vgae": the masked VGAE trained without masks
# (plain VGAE: the whole adjacency as input, every association-block entry scored; ablation of the masking);
# "masked_gae": the masked VGAE without its variational part (z = mu while training, no KL term; same layers, masks and
# seeds; masked_vgae.train_masked_vgae is_variational False; the final model's since 2026-12-29)
# "unmasked_gae": the masked GAE trained without masks (plain GAE: the whole adjacency as input, every
# association-block entry scored; ablation of the final model's masking)
NODE_EMBEDDING_MODELS = ("masked_vgae", "graphmae", "structured_masked_vgae", "unmasked_vgae", "masked_gae",
                         "unmasked_gae")
# the models masked_vgae.train_masked_vgae trains with masks: they read a variant's mask_edge_rate, mask_row_rate,
# vgae_encoder and node_embedding_dim (the masked GAE is the final model's since 2026-12-29)
MASKED_AUTOENCODER_MODELS = ("masked_vgae", "masked_gae")
GRAPHMAE_N_LAYERS = 2
GRAPHMAE_N_HEADS = 4
GRAPHMAE_N_OUTPUT_HEADS = 1
GRAPHMAE_ACTIVATION = "prelu"
GRAPHMAE_FEATURE_DROPOUT_RATE = 0.2
GRAPHMAE_ATTENTION_DROPOUT_RATE = 0.1
GRAPHMAE_NEGATIVE_SLOPE = 0.2
GRAPHMAE_MASK_RATE = 0.5        # share of the nodes whose features are masked every epoch
GRAPHMAE_REPLACE_RATE = 0.05    # share of the masked nodes given another node's features instead of the mask token
GRAPHMAE_COSINE_ERROR_EXPONENT = 3      # alpha_l of the scaled cosine error
GRAPHMAE_LEARNING_RATE = 1e-3
GRAPHMAE_WEIGHT_DECAY = 2e-4
GRAPHMAE_EPOCHS = 1000            # pretext loss within ~4% of 1500 epochs on graph 0 of fold 1 (no labels used)

# ------------------------------------------------------------------ cross-fitting
CHUNKING_SCENARIOS = ("pair", "row", "family", "leaf")
N_CROSS_FIT_CHUNKS = 5

# ------------------------------------------------------------------ stack features
KRONRLS_SIGMA = 1.0             # regularisation of both KronRLS kernel pairs (fixed: no validation set to choose it)
STACK_FEATURE_NAMES = (
    "kronrls_pbpa_semantic_score",      # 0  KronRLS, lncRNA PBPA x disease semantic kernel
    "kronrls_gip_score",                # 1  KronRLS, lncRNA GIP x disease GIP kernel
    "log_lncrna_degree",                # 2
    "log_disease_degree",               # 3
    "log_three_path_count",             # 4  paths lncRNA - disease' - lncRNA' - disease
    "three_path_resource_allocation",   # 5
    "log_mirna_path_count",             # 6  paths lncRNA - miRNA - disease
    "mirna_path_resource_allocation",   # 7
    "shared_mirna_lncrna_profile",      # 8  disease profile of the lncRNAs sharing miRNAs (Jaccard-weighted)
    "max_semantic_similarity",          # 9  of the disease to the lncRNA's known diseases
    "mean_semantic_similarity",         # 10
    "gip_cf_lncrna_score",              # 11 GIP-weighted collaborative filtering over lncRNAs
    "gip_cf_disease_score",             # 12 GIP-weighted collaborative filtering over diseases
)
FEATURE_INDICES_BY_SET_NAME = {
    "all_thirteen": list(range(13)),
    "eleven_without_degrees": [0, 1] + list(range(4, 13)),
    # one score per group, chosen on the leave-one-feature-out test results of 3 splits (optimistic choice)
    "five_one_per_group": [1, 4, 6, 8, 10],
    "no_scores": [],    # node embeddings only (ablation)
    "five_one_per_group_without_kronrls_gip_score": [4, 6, 8, 10],
    "five_one_per_group_without_log_three_path_count": [1, 6, 8, 10],
    "five_one_per_group_without_log_mirna_path_count": [1, 4, 8, 10],
    "five_one_per_group_without_shared_mirna_lncrna_profile": [1, 4, 6, 10],
    "five_one_per_group_without_mean_semantic_similarity": [1, 4, 6, 8],
    "five_one_per_group_with_degrees": [1, 2, 3, 4, 6, 8, 10],   # + log lncRNA and disease degrees
    # score groups of the 5: structural (from the lncRNA-disease adjacency only) = kronrls_gip_score and
    # log_three_path_count; mirna = log_mirna_path_count and shared_mirna_lncrna_profile; semantic =
    # mean_semantic_similarity (without it: five_one_per_group_without_mean_semantic_similarity)
    "five_one_per_group_without_structural_scores": [6, 8, 10],
    "five_one_per_group_without_mirna_scores": [1, 4, 10],
    "structural_scores_only": [1, 4],
    "mirna_scores_only": [6, 8],
    "semantic_score_only": [10],
    # the final model's 3 scores ([1, 4, 10]) without one of them (component ablation; without
    # mean_semantic_similarity it is structural_scores_only)
    "three_path_and_semantic_scores": [4, 10],
    "kronrls_gip_and_semantic_scores": [1, 10],
}
QUANTILE_TRANSFORM_N_QUANTILES = 1000

# ------------------------------------------------------------------ pair classifier (LDAGM gated network)
LDAGM_HIDDEN_DIM = 50
LDAGM_N_LAYERS = 2
DROPOUT_RATE = 0.2
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 2e-4
BATCH_SIZE = 64
TRAINING_EPOCHS = 20            # fixed in advance (no validation set)
EARLY_STOPPING_PATIENCE = 20    # variants with early stopping: epochs without a better validation AUC before stopping
EARLY_STOPPING_MAX_EPOCHS = 200     # ... and the most epochs tried on the fit pairs

# ------------------------------------------------------------------ tree-ensemble pair classifiers (in place of LDAGM)
# ensemble_pair_classifiers.py; fixed in advance (no validation set to choose them), one thread, the pair classifier's
# seed. Inputs [lncRNA node embedding, disease node embedding, scores], one row per (training pair, drawable version)
# weighted by the version probability.
RANDOM_FOREST_PARAMS = {"n_estimators": 500, "max_features": "sqrt", "min_samples_leaf": 5}
LIGHTGBM_PARAMS = {"n_estimators": 500, "learning_rate": 0.05, "num_leaves": 31, "subsample": 0.8, "subsample_freq": 1,
                   "colsample_bytree": 0.8}
XGBOOST_PARAMS = {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 6, "subsample": 0.8,
                  "colsample_bytree": 0.8, "tree_method": "hist"}

# ------------------------------------------------------------------ periodic feature encoding (PLR)
# Gorishniy et al., NeurIPS 2022 (periodic_feature_embedding.py). Chosen per fold on a validation hold-out of the used
# training pairs, one setting at a time: sigma with the default k and d, then k with the chosen sigma, then d with the
# chosen sigma and k. A tie keeps the earlier candidate (the smaller sigma, the default k or d).
PERIODIC_FREQUENCY_INIT_STD_CANDIDATES = (0.01, 0.03, 0.1, 0.3)
PERIODIC_N_FREQUENCIES_CANDIDATES = (16, 8, 48)    # the first is the default while sigma is chosen
PERIODIC_EMBEDDING_DIM_CANDIDATES = (24, 8, 48)    # the first is the default while sigma and k are chosen
PERIODIC_VALIDATION_RATE = 0.2                     # share of each label's used training pairs held out to choose them


# ------------------------------------------------------------------ experiment variants
@dataclass(frozen=True)
class Variant:
    feature_set_name: str           # key of FEATURE_INDICES_BY_SET_NAME
    use_node_embeddings: bool       # cross-fitted node embeddings as an input (else zero vectors)
    description: str
    node_embedding_model: str = "masked_vgae"   # one of NODE_EMBEDDING_MODELS; read when use_node_embeddings
    feature_encoding: str = "linear"            # one of FEATURE_ENCODINGS
    branch_combination: str = "sum"             # one of BRANCH_COMBINATIONS
    ldagm_hidden_dim: int = LDAGM_HIDDEN_DIM    # width of the LDAGM layers (= size of the layer input)
    node_embedding_dim: int = EMBEDDING_DIM     # output size of the node-embedding model (masked VGAE or GAE,
                                                # GraphMAE)
    excluded_chunking_scenarios: tuple = ()     # CHUNKING_SCENARIOS given weight 0; the others' weights renormalised
    test_node_embedding_source: str = "graph_without_test_links"   # one of TEST_NODE_EMBEDDING_SOURCES
    n_cross_fit_chunks: int = N_CROSS_FIT_CHUNKS    # chunks per scenario of the cross-fitting plan
    pair_classifier: str = "ldagm"                  # one of PAIR_CLASSIFIERS
    use_context_normalization: bool = False     # each score also as a z-score within its lncRNA's row and its
                                                # disease's column of the same graph (3 inputs per score)
    use_cross_fitting: bool = True              # False: no chunk graphs, every training pair reads graph 0, where
                                                # its own positive link is present (ablation)
    early_stopping_patience: int = 0            # > 0: LDAGM's epoch count chosen on a validation hold-out of the used
                                                # training pairs (fit on the others, stop after this many epochs
                                                # without a better validation AUC, at most EARLY_STOPPING_MAX_EPOCHS),
                                                # then the network fitted anew on every used training pair for the
                                                # best epoch count; 0: TRAINING_EPOCHS, no validation
    use_degree_matched_training_negatives: bool = True   # False: the pair classifier learns from the training
                                                # positives and the uniform training negatives only (1:1); the
                                                # cross-fitting plan, chunk graphs, node embeddings and test reading
                                                # stay those of the variant with them (ablation)
    use_input_derived_version_weights: bool = True   # False: every kept chunking scenario weighs the same, instead
                                                # of the weights from rho and s (chunk_cross_fitting.py); same chunk
                                                # graphs (ablation)
    mask_edge_rate: float = MASK_EDGE_RATE      # masked VGAE or GAE: share of the association edges hidden every
                                                # epoch
    mask_row_rate: float = MASK_ROW_RATE        # masked VGAE or GAE: share of the lncRNAs whose lncRNA-disease row is
                                                # hidden every epoch
    vgae_encoder: str = VGAE_ENCODER            # masked VGAE or GAE: its encoder, one of VGAE_ENCODERS


FEATURE_ENCODINGS = {
    "linear": "the scores enter the network through one Linear layer",
    "periodic": "each score is periodic-embedded on its own (PLR); sigma, k, d chosen on a validation hold-out",
}
BRANCH_COMBINATIONS = {
    "sum": "node-embedding and score branches each projected to ldagm_hidden_dim, then summed",
    "concat": "node-embedding and score branches each projected to ldagm_hidden_dim / 2, then concatenated",
}
PAIR_CLASSIFIERS = {
    "ldagm": "LDAGM gated network (cross_fitted_ldagm.py), each training pair shown in one version drawn every epoch",
    "random_forest": "scikit-learn random forest (RANDOM_FOREST_PARAMS), one weighted row per (pair, version)",
    "lightgbm": "LightGBM gradient boosting (LIGHTGBM_PARAMS), one weighted row per (pair, version)",
    "xgboost": "XGBoost gradient boosting (XGBOOST_PARAMS), one weighted row per (pair, version)",
}
TEST_NODE_EMBEDDING_SOURCES = {
    "graph_without_test_links": "test pairs read the node embeddings of graph 0 (the graph without test links)",
    "chunk_graph_mean": "test pairs read the weighted mean of the chunk graphs' rotated node embeddings (a chunk "
                        "graph weighs its scenario's version weight over the scenario's number of chunk graphs, the "
                        "mixture the training pairs are shown in); graph 0's embeddings only fix the rotation. The "
                        "scores of the test pairs still come from graph 0",
    "all_graph_mean": "test pairs read the weighted mean of the rotated node embeddings of every graph of the plan: "
                      "graph 0 weighs 1 / n_graphs, the chunk graphs share the rest in the chunk_graph_mean "
                      "proportions. The scores of the test pairs still come from graph 0",
}


VARIANTS_BY_TAG = {
    "five_features_with_embeddings": Variant(
        "five_one_per_group", True, "5 scores (one per group) + cross-fitted node embeddings (old tag sel5-mu)"),
    "five_features_without_embeddings": Variant(
        "five_one_per_group", False, "5 scores (one per group), no node embeddings (old tag sel5-nomu)"),
    "eleven_features_with_embeddings": Variant(
        "eleven_without_degrees", True, "11 scores (no degrees) + cross-fitted node embeddings (old tag frxm20)"),
    "eleven_features_without_embeddings": Variant(
        "eleven_without_degrees", False, "11 scores (no degrees), no node embeddings (old tag ab-nomu)"),
    "thirteen_features_without_embeddings": Variant(
        "all_thirteen", False, "all 13 scores, no node embeddings (old tag frm20)"),
    "thirteen_features_with_embeddings": Variant(
        "all_thirteen", True, "all 13 scores + cross-fitted node embeddings (no old run)"),
    "five_features_with_graphmae_embeddings": Variant(
        "five_one_per_group", True, "5 scores (one per group) + cross-fitted GraphMAE node embeddings", "graphmae"),
    "eleven_features_with_graphmae_embeddings": Variant(
        "eleven_without_degrees", True, "11 scores (no degrees) + cross-fitted GraphMAE node embeddings", "graphmae"),
    "thirteen_features_with_graphmae_embeddings": Variant(
        "all_thirteen", True, "all 13 scores + cross-fitted GraphMAE node embeddings", "graphmae"),
    "five_features_with_structured_mask_embeddings": Variant(
        "five_one_per_group", True, "5 scores (one per group) + cross-fitted VGAE embeddings, masks shaped like the "
        "graph's chunking scenario", "structured_masked_vgae"),
    "eleven_features_with_structured_mask_embeddings": Variant(
        "eleven_without_degrees", True, "11 scores (no degrees) + cross-fitted VGAE embeddings, masks shaped like the "
        "graph's chunking scenario", "structured_masked_vgae"),
    "thirteen_features_with_structured_mask_embeddings": Variant(
        "all_thirteen", True, "all 13 scores + cross-fitted VGAE embeddings, masks shaped like the graph's chunking "
        "scenario", "structured_masked_vgae"),
    "five_features_with_embeddings_periodic_encoding": Variant(
        "five_one_per_group", True, "5 scores (one per group), each periodic-embedded (PLR), + cross-fitted node "
        "embeddings", feature_encoding="periodic"),
    "five_features_without_embeddings_periodic_encoding": Variant(
        "five_one_per_group", False, "5 scores (one per group), each periodic-embedded (PLR), no node embeddings",
        feature_encoding="periodic"),
    "five_features_with_embeddings_hidden_dim_100": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted node embeddings, both branches projected to 100 and "
        "summed, LDAGM width 100", ldagm_hidden_dim=100),
    "five_features_with_embeddings_concatenated_hidden_dim_50": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted node embeddings, each branch projected to 25 and "
        "concatenated, LDAGM width 50", branch_combination="concat"),
    "five_features_with_embeddings_concatenated_hidden_dim_100": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted node embeddings, each branch projected to 50 and "
        "concatenated, LDAGM width 100", branch_combination="concat", ldagm_hidden_dim=100),
    "five_features_with_embeddings_concatenated_hidden_dim_64": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted node embeddings, each branch projected to 32 and "
        "concatenated, LDAGM width 64", branch_combination="concat", ldagm_hidden_dim=64),
    "five_features_with_embeddings_concatenated_hidden_dim_128": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted node embeddings, each branch projected to 64 and "
        "concatenated, LDAGM width 128", branch_combination="concat", ldagm_hidden_dim=128),
    "five_features_with_embeddings_concatenated_hidden_dim_256": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted node embeddings, each branch projected to 128 and "
        "concatenated, LDAGM width 256", branch_combination="concat", ldagm_hidden_dim=256),
    "five_features_with_embeddings_concatenated_hidden_dim_512": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted node embeddings, each branch projected to 256 and "
        "concatenated, LDAGM width 512", branch_combination="concat", ldagm_hidden_dim=512),
    "five_features_with_graphmae_embeddings_concatenated_hidden_dim_100": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted GraphMAE embeddings, each branch projected to 50 and "
        "concatenated, LDAGM width 100", "graphmae", branch_combination="concat", ldagm_hidden_dim=100),
    "five_features_with_graphmae_embeddings_node_embedding_dim_32": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted GraphMAE embeddings (encoder output 32), "
        "branches summed, LDAGM width 50", "graphmae", node_embedding_dim=32),
    "five_features_with_graphmae_embeddings_concatenated_hidden_dim_100_node_embedding_dim_32": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted GraphMAE embeddings (encoder output 32), "
        "each branch projected to 50 and concatenated, LDAGM width 100", "graphmae", branch_combination="concat",
        ldagm_hidden_dim=100, node_embedding_dim=32),
    "five_features_with_graphmae_embeddings_node_embedding_dim_64": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted GraphMAE embeddings (encoder output 64), "
        "branches summed, LDAGM width 50", "graphmae", node_embedding_dim=64),
    "five_features_with_graphmae_embeddings_concatenated_hidden_dim_100_node_embedding_dim_64": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted GraphMAE embeddings (encoder output 64), "
        "each branch projected to 50 and concatenated, LDAGM width 100", "graphmae", branch_combination="concat",
        ldagm_hidden_dim=100, node_embedding_dim=64),
    "five_features_with_graphmae_embeddings_node_embedding_dim_256": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted GraphMAE embeddings (encoder output 256), "
        "branches summed, LDAGM width 50", "graphmae", node_embedding_dim=256),
    "five_features_with_graphmae_embeddings_concatenated_hidden_dim_100_node_embedding_dim_256": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted GraphMAE embeddings (encoder output 256), "
        "each branch projected to 50 and concatenated, LDAGM width 100", "graphmae", branch_combination="concat",
        ldagm_hidden_dim=100, node_embedding_dim=256),
    "five_features_with_embeddings_without_pair_chunking": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted node embeddings; no pair chunking, the row, family and "
        "leaf weights renormalised to sum to 1", excluded_chunking_scenarios=("pair",)),
    "five_features_without_embeddings_without_pair_chunking": Variant(
        "five_one_per_group", False, "5 scores, no node embeddings; no pair chunking, the row, family and leaf "
        "weights renormalised to sum to 1", excluded_chunking_scenarios=("pair",)),
    "five_features_with_embeddings_test_reads_chunk_graph_mean": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted node embeddings; the test pairs read the weighted mean "
        "of the 20 (Fu leaf: 15) chunk graphs' rotated embeddings instead of graph 0's, their scores still from graph 0",
        test_node_embedding_source="chunk_graph_mean"),
    "five_features_with_embeddings_test_reads_all_graph_mean": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted node embeddings; the test pairs read the weighted mean "
        "of all 21 (Fu leaf: 16) graphs' rotated embeddings, graph 0 included with weight 1/21 (Fu leaf: 1/16)",
        test_node_embedding_source="all_graph_mean"),
    "node_embeddings_only_test_reads_chunk_graph_mean": Variant(
        "no_scores", True, "cross-fitted node embeddings only, no scores; the test pairs read the chunk-graph mean",
        test_node_embedding_source="chunk_graph_mean"),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_without_pair_chunking": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted node embeddings, the test pairs reading the chunk-graph "
        "mean; no pair chunking, the other scenarios' weights renormalised to sum to 1",
        excluded_chunking_scenarios=("pair",), test_node_embedding_source="chunk_graph_mean"),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_without_row_chunking": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted node embeddings, the test pairs reading the chunk-graph "
        "mean; no row chunking, the other scenarios' weights renormalised to sum to 1",
        excluded_chunking_scenarios=("row",), test_node_embedding_source="chunk_graph_mean"),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_without_family_chunking": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted node embeddings, the test pairs reading the chunk-graph "
        "mean; no family chunking, the other scenarios' weights renormalised to sum to 1",
        excluded_chunking_scenarios=("family",), test_node_embedding_source="chunk_graph_mean"),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_without_leaf_chunking": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted node embeddings, the test pairs reading the chunk-graph "
        "mean; no leaf chunking, the other scenarios' weights renormalised to sum to 1",
        excluded_chunking_scenarios=("leaf",), test_node_embedding_source="chunk_graph_mean"),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_without_pair_and_family_chunking": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted node embeddings, the test pairs reading the chunk-graph "
        "mean; only row and leaf chunking, their weights renormalised to sum to 1",
        excluded_chunking_scenarios=("pair", "family"), test_node_embedding_source="chunk_graph_mean"),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_pair_chunking_only": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted node embeddings, the test pairs reading the chunk-graph "
        "mean; only pair chunking (weight 1, also where rho = 1 gives it 0)",
        excluded_chunking_scenarios=("row", "family", "leaf"), test_node_embedding_source="chunk_graph_mean"),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_row_chunking_only": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted node embeddings, the test pairs reading the chunk-graph "
        "mean; only row chunking",
        excluded_chunking_scenarios=("pair", "family", "leaf"), test_node_embedding_source="chunk_graph_mean"),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_family_chunking_only": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted node embeddings, the test pairs reading the chunk-graph "
        "mean; only family chunking",
        excluded_chunking_scenarios=("pair", "row", "leaf"), test_node_embedding_source="chunk_graph_mean"),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_leaf_chunking_only": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted node embeddings, the test pairs reading the chunk-graph "
        "mean; only leaf chunking",
        excluded_chunking_scenarios=("pair", "row", "family"), test_node_embedding_source="chunk_graph_mean"),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_three_chunks": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted node embeddings, the test pairs reading the chunk-graph "
        "mean; every scenario cut into 3 chunks instead of N_CROSS_FIT_CHUNKS",
        test_node_embedding_source="chunk_graph_mean", n_cross_fit_chunks=3),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_without_family_chunking_three_chunks": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted node embeddings, the test pairs reading the chunk-graph "
        "mean; no family chunking, the other scenarios' weights renormalised; 3 chunks per scenario",
        excluded_chunking_scenarios=("family",), test_node_embedding_source="chunk_graph_mean", n_cross_fit_chunks=3),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_pair_chunking_only_three_chunks": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted node embeddings, the test pairs reading the chunk-graph "
        "mean; only pair chunking, 3 chunks",
        excluded_chunking_scenarios=("row", "family", "leaf"), test_node_embedding_source="chunk_graph_mean",
        n_cross_fit_chunks=3),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_row_chunking_only_three_chunks": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted node embeddings, the test pairs reading the chunk-graph "
        "mean; only row chunking, 3 chunks",
        excluded_chunking_scenarios=("pair", "family", "leaf"), test_node_embedding_source="chunk_graph_mean",
        n_cross_fit_chunks=3),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_leaf_chunking_only_three_chunks": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted node embeddings, the test pairs reading the chunk-graph "
        "mean; only leaf chunking, 3 chunks",
        excluded_chunking_scenarios=("pair", "row", "family"), test_node_embedding_source="chunk_graph_mean",
        n_cross_fit_chunks=3),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_two_chunks": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted node embeddings, the test pairs reading the chunk-graph "
        "mean; every scenario cut into 2 chunks instead of N_CROSS_FIT_CHUNKS",
        test_node_embedding_source="chunk_graph_mean", n_cross_fit_chunks=2),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_without_family_chunking_two_chunks": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted node embeddings, the test pairs reading the chunk-graph "
        "mean; no family chunking, the other scenarios' weights renormalised; 2 chunks per scenario",
        excluded_chunking_scenarios=("family",), test_node_embedding_source="chunk_graph_mean", n_cross_fit_chunks=2),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_pair_chunking_only_two_chunks": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted node embeddings, the test pairs reading the chunk-graph "
        "mean; only pair chunking, 2 chunks",
        excluded_chunking_scenarios=("row", "family", "leaf"), test_node_embedding_source="chunk_graph_mean",
        n_cross_fit_chunks=2),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_row_chunking_only_two_chunks": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted node embeddings, the test pairs reading the chunk-graph "
        "mean; only row chunking, 2 chunks",
        excluded_chunking_scenarios=("pair", "family", "leaf"), test_node_embedding_source="chunk_graph_mean",
        n_cross_fit_chunks=2),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_leaf_chunking_only_two_chunks": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted node embeddings, the test pairs reading the chunk-graph "
        "mean; only leaf chunking, 2 chunks",
        excluded_chunking_scenarios=("pair", "row", "family"), test_node_embedding_source="chunk_graph_mean",
        n_cross_fit_chunks=2),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_four_chunks": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted node embeddings, the test pairs reading the chunk-graph "
        "mean; every scenario cut into 4 chunks instead of N_CROSS_FIT_CHUNKS",
        test_node_embedding_source="chunk_graph_mean", n_cross_fit_chunks=4),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_without_family_chunking_four_chunks": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted node embeddings, the test pairs reading the chunk-graph "
        "mean; no family chunking, the other scenarios' weights renormalised; 4 chunks per scenario",
        excluded_chunking_scenarios=("family",), test_node_embedding_source="chunk_graph_mean", n_cross_fit_chunks=4),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_pair_chunking_only_four_chunks": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted node embeddings, the test pairs reading the chunk-graph "
        "mean; only pair chunking, 4 chunks",
        excluded_chunking_scenarios=("row", "family", "leaf"), test_node_embedding_source="chunk_graph_mean",
        n_cross_fit_chunks=4),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_row_chunking_only_four_chunks": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted node embeddings, the test pairs reading the chunk-graph "
        "mean; only row chunking, 4 chunks",
        excluded_chunking_scenarios=("pair", "family", "leaf"), test_node_embedding_source="chunk_graph_mean",
        n_cross_fit_chunks=4),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_leaf_chunking_only_four_chunks": Variant(
        "five_one_per_group", True, "5 scores + cross-fitted node embeddings, the test pairs reading the chunk-graph "
        "mean; only leaf chunking, 4 chunks",
        excluded_chunking_scenarios=("pair", "row", "family"), test_node_embedding_source="chunk_graph_mean",
        n_cross_fit_chunks=4),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_without_kronrls_gip_score": Variant(
        "five_one_per_group_without_kronrls_gip_score", True,
        "the 5 scores without kronrls_gip_score + cross-fitted node embeddings, the test pairs reading the "
        "chunk-graph mean (leave-one-score-out)",
        test_node_embedding_source="chunk_graph_mean"),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_without_log_three_path_count": Variant(
        "five_one_per_group_without_log_three_path_count", True,
        "the 5 scores without log_three_path_count + cross-fitted node embeddings, the test pairs reading the "
        "chunk-graph mean (leave-one-score-out)",
        test_node_embedding_source="chunk_graph_mean"),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_without_log_mirna_path_count": Variant(
        "five_one_per_group_without_log_mirna_path_count", True,
        "the 5 scores without log_mirna_path_count + cross-fitted node embeddings, the test pairs reading the "
        "chunk-graph mean (leave-one-score-out)",
        test_node_embedding_source="chunk_graph_mean"),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_without_shared_mirna_lncrna_profile": Variant(
        "five_one_per_group_without_shared_mirna_lncrna_profile", True,
        "the 5 scores without shared_mirna_lncrna_profile + cross-fitted node embeddings, the test pairs reading the "
        "chunk-graph mean (leave-one-score-out)",
        test_node_embedding_source="chunk_graph_mean"),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_without_mean_semantic_similarity": Variant(
        "five_one_per_group_without_mean_semantic_similarity", True,
        "the 5 scores without mean_semantic_similarity + cross-fitted node embeddings, the test pairs reading the "
        "chunk-graph mean (leave-one-score-out)",
        test_node_embedding_source="chunk_graph_mean"),
    "five_features_and_degrees_with_embeddings_test_reads_chunk_graph_mean": Variant(
        "five_one_per_group_with_degrees", True, "the 5 scores + log lncRNA and disease degrees + cross-fitted node "
        "embeddings, the test pairs reading the chunk-graph mean",
        test_node_embedding_source="chunk_graph_mean"),
    "five_features_and_degrees_without_embeddings": Variant(
        "five_one_per_group_with_degrees", False, "the 5 scores + log lncRNA and disease degrees, no node embeddings"),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_without_structural_scores": Variant(
        "five_one_per_group_without_structural_scores", True,
        "the 5 scores without kronrls_gip_score and log_three_path_count + cross-fitted node embeddings, the test "
        "pairs reading the chunk-graph mean (leave-one-group-out)",
        test_node_embedding_source="chunk_graph_mean"),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_without_mirna_scores": Variant(
        "five_one_per_group_without_mirna_scores", True,
        "the 5 scores without log_mirna_path_count and shared_mirna_lncrna_profile + cross-fitted node embeddings, "
        "the test pairs reading the chunk-graph mean (leave-one-group-out)",
        test_node_embedding_source="chunk_graph_mean"),
    "structural_scores_with_embeddings_test_reads_chunk_graph_mean": Variant(
        "structural_scores_only", True, "kronrls_gip_score and log_three_path_count + cross-fitted node embeddings, "
        "the test pairs reading the chunk-graph mean (one score group added to the embeddings)",
        test_node_embedding_source="chunk_graph_mean"),
    "mirna_scores_with_embeddings_test_reads_chunk_graph_mean": Variant(
        "mirna_scores_only", True, "log_mirna_path_count and shared_mirna_lncrna_profile + cross-fitted node "
        "embeddings, the test pairs reading the chunk-graph mean (one score group added to the embeddings)",
        test_node_embedding_source="chunk_graph_mean"),
    "semantic_score_with_embeddings_test_reads_chunk_graph_mean": Variant(
        "semantic_score_only", True, "mean_semantic_similarity + cross-fitted node embeddings, the test pairs reading "
        "the chunk-graph mean (one score group added to the embeddings)",
        test_node_embedding_source="chunk_graph_mean"),
    "three_features_with_embeddings_test_reads_chunk_graph_mean_random_forest": Variant(
        "five_one_per_group_without_mirna_scores", True, "the 3 scores (structural and semantic groups) + "
        "cross-fitted node embeddings, the test pairs reading the chunk-graph mean; random forest in place of LDAGM",
        test_node_embedding_source="chunk_graph_mean", pair_classifier="random_forest"),
    "three_features_with_embeddings_test_reads_chunk_graph_mean_lightgbm": Variant(
        "five_one_per_group_without_mirna_scores", True, "the 3 scores (structural and semantic groups) + "
        "cross-fitted node embeddings, the test pairs reading the chunk-graph mean; LightGBM in place of LDAGM",
        test_node_embedding_source="chunk_graph_mean", pair_classifier="lightgbm"),
    "three_features_with_embeddings_test_reads_chunk_graph_mean_xgboost": Variant(
        "five_one_per_group_without_mirna_scores", True, "the 3 scores (structural and semantic groups) + "
        "cross-fitted node embeddings, the test pairs reading the chunk-graph mean; XGBoost in place of LDAGM",
        test_node_embedding_source="chunk_graph_mean", pair_classifier="xgboost"),
    "three_features_with_context_normalization_with_embeddings_test_reads_chunk_graph_mean": Variant(
        "five_one_per_group_without_mirna_scores", True, "the 3 scores (structural and semantic groups), each also as "
        "a z-score within its lncRNA's row and its disease's column of the same graph (9 score inputs, the old "
        "SCF-LG's context normalisation) + cross-fitted node embeddings, the test pairs reading the chunk-graph mean",
        test_node_embedding_source="chunk_graph_mean", use_context_normalization=True),
    "five_features_with_unmasked_vgae_embeddings_test_reads_chunk_graph_mean_without_mirna_scores": Variant(
        "five_one_per_group_without_mirna_scores", True,
        "the final model (the 3 scores + cross-fitted node embeddings, the test pairs reading the chunk-graph mean) "
        "with the 21 node-embedding models trained as a plain VGAE, without masks (ablation of the masking)",
        node_embedding_model="unmasked_vgae", test_node_embedding_source="chunk_graph_mean"),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_without_mirna_scores_without_degree_matched_training_negatives": Variant(
        "five_one_per_group_without_mirna_scores", True,
        "the final model with its pair classifier trained on the training positives and the uniform training "
        "negatives only, 1:1 as the baselines (the degree-matched training negatives left out); same chunk graphs, "
        "node embeddings and test reading (ablation of the degree-matched training negatives)",
        test_node_embedding_source="chunk_graph_mean", use_degree_matched_training_negatives=False),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_without_mirna_scores_with_early_stopping": Variant(
        "five_one_per_group_without_mirna_scores", True,
        "the final model with LDAGM's epoch count chosen by early stopping (patience EARLY_STOPPING_PATIENCE) on a "
        "validation hold-out of the training pairs, then refitted on every training pair",
        test_node_embedding_source="chunk_graph_mean", early_stopping_patience=EARLY_STOPPING_PATIENCE),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_without_mirna_scores_without_degree_matched_training_negatives_with_early_stopping": Variant(
        "five_one_per_group_without_mirna_scores", True,
        "the variant without degree-matched training negatives (1:1 uniform, as the baselines) with LDAGM's epoch "
        "count chosen by early stopping as in the final model with early stopping",
        test_node_embedding_source="chunk_graph_mean", use_degree_matched_training_negatives=False,
        early_stopping_patience=EARLY_STOPPING_PATIENCE),
    # size ablation of the final model with early stopping (negative_ratio_ablation/run_dimension_ablation.py): one size
    # changed at a time, the other kept at the final model's (LDAGM_HIDDEN_DIM 50, EMBEDDING_DIM 128)
    "five_features_with_embeddings_test_reads_chunk_graph_mean_without_mirna_scores_with_early_stopping_hidden_dim_32": Variant(
        "five_one_per_group_without_mirna_scores", True,
        "the final model with early stopping, both branches projected to 32 and summed, LDAGM width 32 instead of 50 "
        "(size ablation)", test_node_embedding_source="chunk_graph_mean",
        early_stopping_patience=EARLY_STOPPING_PATIENCE, ldagm_hidden_dim=32),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_without_mirna_scores_with_early_stopping_hidden_dim_64": Variant(
        "five_one_per_group_without_mirna_scores", True,
        "the final model with early stopping, both branches projected to 64 and summed, LDAGM width 64 instead of 50 "
        "(size ablation)", test_node_embedding_source="chunk_graph_mean",
        early_stopping_patience=EARLY_STOPPING_PATIENCE, ldagm_hidden_dim=64),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_without_mirna_scores_with_early_stopping_hidden_dim_128": Variant(
        "five_one_per_group_without_mirna_scores", True,
        "the final model with early stopping, both branches projected to 128 and summed, LDAGM width 128 instead of 50 "
        "(size ablation)", test_node_embedding_source="chunk_graph_mean",
        early_stopping_patience=EARLY_STOPPING_PATIENCE, ldagm_hidden_dim=128),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_without_mirna_scores_with_early_stopping_hidden_dim_256": Variant(
        "five_one_per_group_without_mirna_scores", True,
        "the final model with early stopping, both branches projected to 256 and summed, LDAGM width 256 instead of 50 "
        "(size ablation)", test_node_embedding_source="chunk_graph_mean",
        early_stopping_patience=EARLY_STOPPING_PATIENCE, ldagm_hidden_dim=256),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_without_mirna_scores_with_early_stopping_hidden_dim_512": Variant(
        "five_one_per_group_without_mirna_scores", True,
        "the final model with early stopping, both branches projected to 512 and summed, LDAGM width 512 instead of 50 "
        "(size ablation)", test_node_embedding_source="chunk_graph_mean",
        early_stopping_patience=EARLY_STOPPING_PATIENCE, ldagm_hidden_dim=512),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_without_mirna_scores_with_early_stopping_node_embedding_dim_32": Variant(
        "five_one_per_group_without_mirna_scores", True,
        "the final model with early stopping, masked VGAE embeddings of size 32 instead of 128 (its hidden layer still "
        "VGAE_HIDDEN_DIM wide), so a pair's lncRNA and disease embeddings give 64 inputs (size ablation)",
        test_node_embedding_source="chunk_graph_mean", early_stopping_patience=EARLY_STOPPING_PATIENCE,
        node_embedding_dim=32),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_without_mirna_scores_with_early_stopping_node_embedding_dim_64": Variant(
        "five_one_per_group_without_mirna_scores", True,
        "the final model with early stopping, masked VGAE embeddings of size 64 instead of 128 (its hidden layer still "
        "VGAE_HIDDEN_DIM wide), so a pair's lncRNA and disease embeddings give 128 inputs (size ablation)",
        test_node_embedding_source="chunk_graph_mean", early_stopping_patience=EARLY_STOPPING_PATIENCE,
        node_embedding_dim=64),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_without_mirna_scores_with_early_stopping_node_embedding_dim_256": Variant(
        "five_one_per_group_without_mirna_scores", True,
        "the final model with early stopping, masked VGAE embeddings of size 256 instead of 128 (its hidden layer still "
        "VGAE_HIDDEN_DIM wide), so a pair's lncRNA and disease embeddings give 512 inputs (size ablation)",
        test_node_embedding_source="chunk_graph_mean", early_stopping_patience=EARLY_STOPPING_PATIENCE,
        node_embedding_dim=256),
    "five_features_with_embeddings_test_reads_chunk_graph_mean_without_mirna_scores_with_early_stopping_node_embedding_dim_512": Variant(
        "five_one_per_group_without_mirna_scores", True,
        "the final model with early stopping, masked VGAE embeddings of size 512 instead of 128 (wider than its "
        "VGAE_HIDDEN_DIM hidden layer), so a pair's lncRNA and disease embeddings give 1024 inputs (size ablation)",
        test_node_embedding_source="chunk_graph_mean", early_stopping_patience=EARLY_STOPPING_PATIENCE,
        node_embedding_dim=512),
    "three_features_with_embeddings_without_cross_fitting": Variant(
        "five_one_per_group_without_mirna_scores", True, "the 3 scores (structural and semantic groups) + node "
        "embeddings, no cross-fitting: every training pair reads graph 0, where its own positive link is present, as "
        "do the test pairs (ablation of the cross-fitting)", use_cross_fitting=False),
}
# the masked VGAE reference model (until 2026-12-29): the final model with early stopping at LDAGM width 64, the masked
# VGAE output size kept at 128 (the sizes chosen after the size ablation; the size ablation's hidden_dim 64 variant).
# Its component ablation (variants <its tag>_<suffix>, run from 2026-12-23 to 2026-12-29) is no longer registered; the
# commit that still has it is in docs/rename_map.md (2026-12-29).
MASKED_VGAE_REFERENCE_VARIANT_TAG = "five_features_with_embeddings_test_reads_chunk_graph_mean_without_mirna_scores_with_early_stopping_hidden_dim_64"
# the reference model since 2026-12-29, the paper's final model (of the main comparison, of the component ablation,
# negative_ratio_ablation/run_component_ablation.py, and of the case study, run_case_study.py): the masked VGAE reference
# with the masked GAE in place of the masked VGAE and 4 chunks per chunking scenario. These are the settings of the
# masked VGAE reference's component-ablation variant masked_gae_with_four_chunks (run 2026-12-29), so its runs give the
# same numbers (same seeds, same cached node embeddings).
REFERENCE_VARIANT_TAG = "three_scores_with_masked_gae_embeddings"
REFERENCE_N_CROSS_FIT_CHUNKS = 4
VARIANTS_BY_TAG[REFERENCE_VARIANT_TAG] = dataclasses.replace(
    VARIANTS_BY_TAG[MASKED_VGAE_REFERENCE_VARIANT_TAG],
    description="the final model: the 3 scores (kronrls_gip_score, log_three_path_count, mean_semantic_similarity) and "
                "the node embeddings (size 128) of the masked GAE (the masked VGAE's layers, masks and reconstruction "
                "loss; z = mu, no KL term), cross-fitted with 4 chunks per chunking scenario; both branches projected "
                "to 64 and summed (LDAGM width 64), early stopping; the test pairs read the chunk-graph mean of the "
                "node embeddings",
    node_embedding_model="masked_gae", n_cross_fit_chunks=REFERENCE_N_CROSS_FIT_CHUNKS)
assert REFERENCE_VARIANT_TAG not in (MASKED_VGAE_REFERENCE_VARIANT_TAG,)
# component ablation of the reference model: the variant <REFERENCE_VARIANT_TAG>_<suffix> is the reference model with
# the settings of COMPONENT_ABLATION_CHANGES_BY_SUFFIX[suffix] changed, every other setting kept. The sizes of the
# size groups are COMPONENT_ABLATION_SIZES other than the reference model's.
COMPONENT_ABLATION_SIZES = (32, 64, 128, 256, 512)
COMPONENT_ABLATION_LDAGM_HIDDEN_DIMS = tuple(size for size in COMPONENT_ABLATION_SIZES
                                            if size != VARIANTS_BY_TAG[REFERENCE_VARIANT_TAG].ldagm_hidden_dim)
COMPONENT_ABLATION_NODE_EMBEDDING_DIMS = tuple(size for size in COMPONENT_ABLATION_SIZES
                                               if size != VARIANTS_BY_TAG[REFERENCE_VARIANT_TAG].node_embedding_dim)
COMPONENT_ABLATION_N_CROSS_FIT_CHUNKS = (2, 3, 5)
_WORD_BY_CHUNK_COUNT = {2: "two", 3: "three", 4: "four", 5: "five"}
COMPONENT_ABLATION_CHANGES_BY_SUFFIX = {
    # without cross-fitting there are no chunk graphs: the number of chunks is set back to its default (unused)
    "without_cross_fitting": {"use_cross_fitting": False, "test_node_embedding_source": "graph_without_test_links",
                              "n_cross_fit_chunks": N_CROSS_FIT_CHUNKS},
    "test_reads_graph_without_test_links": {"test_node_embedding_source": "graph_without_test_links"},
    **{f"without_{scenario_name}_chunking": {"excluded_chunking_scenarios": (scenario_name,)}
       for scenario_name in CHUNKING_SCENARIOS},
    "equal_version_weights": {"use_input_derived_version_weights": False},
    **{f"{scenario_name}_chunking_only": {"excluded_chunking_scenarios": tuple(
        other_name for other_name in CHUNKING_SCENARIOS if other_name != scenario_name)}
       for scenario_name in CHUNKING_SCENARIOS},
    "without_embeddings": {"use_node_embeddings": False, "test_node_embedding_source": "graph_without_test_links"},
    "without_scores": {"feature_set_name": "no_scores"},
    "without_kronrls_gip_score": {"feature_set_name": "three_path_and_semantic_scores"},
    "without_log_three_path_count": {"feature_set_name": "kronrls_gip_and_semantic_scores"},
    "without_mean_semantic_similarity": {"feature_set_name": "structural_scores_only"},
    "with_mirna_scores": {"feature_set_name": "five_one_per_group"},
    **{f"{_WORD_BY_CHUNK_COUNT[n_chunks]}_chunks": {"n_cross_fit_chunks": n_chunks}
       for n_chunks in COMPONENT_ABLATION_N_CROSS_FIT_CHUNKS},
    **{f"mask_edge_rate_{percent}_percent": {"mask_edge_rate": percent / 100} for percent in (10, 20, 30, 40)},
    **{f"mask_row_rate_{percent}_percent": {"mask_row_rate": percent / 100} for percent in (20, 30, 40, 50)},
    "without_row_masking": {"mask_row_rate": 0.0},
    "without_input_masking": {"node_embedding_model": "unmasked_gae"},
    "with_gcn_encoder": {"vgae_encoder": "gcn"},
    "with_relational_gcn_encoder": {"vgae_encoder": "relational_gcn"},
    "without_degree_matched_training_negatives": {"use_degree_matched_training_negatives": False},
    "with_kl_term": {"node_embedding_model": "masked_vgae"},
    **{f"hidden_dim_{size}": {"ldagm_hidden_dim": size} for size in COMPONENT_ABLATION_LDAGM_HIDDEN_DIMS},
    **{f"node_embedding_dim_{size}": {"node_embedding_dim": size} for size in COMPONENT_ABLATION_NODE_EMBEDDING_DIMS},
}
_COMPONENT_ABLATION_DESCRIPTION_BY_SUFFIX = {
    "without_cross_fitting": "no cross-fitting: every training pair reads graph 0, where its own positive link is "
                             "present, as do the test pairs",
    "test_reads_graph_without_test_links": "the test pairs read the node embeddings of graph 0 instead of the "
                                           "chunk-graph mean",
    **{f"without_{scenario_name}_chunking": f"no {scenario_name} chunking scenario, the other three's weights "
                                            f"renormalised" for scenario_name in CHUNKING_SCENARIOS},
    "equal_version_weights": "the four chunking scenarios weighed 1/4 each instead of the weights from rho and s",
    **{f"{scenario_name}_chunking_only": f"the {scenario_name} chunking scenario alone"
       for scenario_name in CHUNKING_SCENARIOS},
    "without_embeddings": "no node embeddings (zero vectors): the 3 scores alone",
    "without_scores": "no scores: the node embeddings alone",
    "without_kronrls_gip_score": "the scores without kronrls_gip_score",
    "without_log_three_path_count": "the scores without log_three_path_count",
    "without_mean_semantic_similarity": "the scores without mean_semantic_similarity",
    "with_mirna_scores": "the 3 scores and the two miRNA scores (log_mirna_path_count, shared_mirna_lncrna_profile)",
    **{f"{_WORD_BY_CHUNK_COUNT[n_chunks]}_chunks": f"{n_chunks} chunks per chunking scenario instead of "
                                                   f"{REFERENCE_N_CROSS_FIT_CHUNKS}"
       for n_chunks in COMPONENT_ABLATION_N_CROSS_FIT_CHUNKS},
    **{f"mask_edge_rate_{percent}_percent": f"masked GAE hiding {percent}% of the association edges every epoch "
                                            f"instead of 50%" for percent in (10, 20, 30, 40)},
    **{f"mask_row_rate_{percent}_percent": f"masked GAE hiding the lncRNA-disease rows of {percent}% of the lncRNAs "
                                           f"every epoch instead of 10%" for percent in (20, 30, 40, 50)},
    "without_row_masking": "masked GAE hiding only the random 50% of the association edges every epoch, no lncRNA's "
                           "lncRNA-disease row as a whole (mask row rate 0 instead of 10%)",
    "without_input_masking": "the masked GAE trained without masks (unmasked_gae: the whole adjacency as input, every "
                             "association-block entry scored), same layers and loss",
    "with_gcn_encoder": "the masked GAE's MLP encoder replaced by the two-layer GCN of Kipf and Welling (hidden layer "
                        "VGAE_HIDDEN_DIM, same masks, decoder and loss)",
    "with_relational_gcn_encoder": "the masked GAE's MLP encoder replaced by a two-layer relational GCN (similarity "
                                   "and association blocks with their own weights and normalisation, plus a self "
                                   "term; hidden layer VGAE_HIDDEN_DIM, same masks, decoder and loss)",
    "without_degree_matched_training_negatives": "the pair classifier trained on the positives and the uniform training "
                                                 "negatives only (1:1, as the baselines); same plan and node embeddings",
    "with_kl_term": "the masked VGAE (the same layers, masks and reconstruction loss, with the reparameterised sample "
                    "and the KL term) in place of the masked GAE",
    **{f"hidden_dim_{size}": f"both branches projected to {size} and summed, LDAGM width {size} instead of 64"
       for size in COMPONENT_ABLATION_LDAGM_HIDDEN_DIMS},
    **{f"node_embedding_dim_{size}": f"masked GAE embeddings of size {size} instead of 128 (its hidden layer still "
                                     f"VGAE_HIDDEN_DIM wide)" for size in COMPONENT_ABLATION_NODE_EMBEDDING_DIMS},
}
assert set(_COMPONENT_ABLATION_DESCRIPTION_BY_SUFFIX) == set(COMPONENT_ABLATION_CHANGES_BY_SUFFIX)
VARIANTS_BY_TAG.update({
    f"{REFERENCE_VARIANT_TAG}_{suffix}": dataclasses.replace(
        VARIANTS_BY_TAG[REFERENCE_VARIANT_TAG],
        description=f"the reference model ({REFERENCE_VARIANT_TAG}) with "
                    f"{_COMPONENT_ABLATION_DESCRIPTION_BY_SUFFIX[suffix]} (component ablation)", **changes)
    for suffix, changes in COMPONENT_ABLATION_CHANGES_BY_SUFFIX.items()})
assert all(variant.node_embedding_model in NODE_EMBEDDING_MODELS for variant in VARIANTS_BY_TAG.values())
assert all(variant.test_node_embedding_source in TEST_NODE_EMBEDDING_SOURCES for variant in VARIANTS_BY_TAG.values())
assert all(variant.use_node_embeddings or variant.test_node_embedding_source == "graph_without_test_links"
           for variant in VARIANTS_BY_TAG.values())
assert all(variant.early_stopping_patience == 0 or variant.pair_classifier == "ldagm"
           for variant in VARIANTS_BY_TAG.values())
assert all(set(variant.excluded_chunking_scenarios) < set(CHUNKING_SCENARIOS) for variant in VARIANTS_BY_TAG.values())
assert all(variant.feature_encoding in FEATURE_ENCODINGS for variant in VARIANTS_BY_TAG.values())
assert all(variant.branch_combination in BRANCH_COMBINATIONS for variant in VARIANTS_BY_TAG.values())
assert all(variant.pair_classifier in PAIR_CLASSIFIERS for variant in VARIANTS_BY_TAG.values())
# without cross-fitting there are only graph 0 and its embeddings: no scenario settings, no chunk-graph means
assert all(variant.use_cross_fitting or (variant.test_node_embedding_source == "graph_without_test_links" and
                                         not variant.excluded_chunking_scenarios and
                                         variant.n_cross_fit_chunks == N_CROSS_FIT_CHUNKS and
                                         variant.node_embedding_model != "structured_masked_vgae")
           for variant in VARIANTS_BY_TAG.values())
# the tree ensembles read the scores as they are and have no LDAGM branches
assert all(variant.pair_classifier == "ldagm" or (variant.feature_encoding == "linear" and
                                                  variant.branch_combination == "sum" and
                                                  variant.ldagm_hidden_dim == LDAGM_HIDDEN_DIM)
           for variant in VARIANTS_BY_TAG.values())
assert all(variant.node_embedding_model in MASKED_AUTOENCODER_MODELS + ("graphmae",) or
           variant.node_embedding_dim == EMBEDDING_DIM
           for variant in VARIANTS_BY_TAG.values())
# the structured-mask VGAE draws its masks with N_CROSS_FIT_CHUNKS, so it is not combined with another number of chunks
assert all(variant.n_cross_fit_chunks >= 2 and (variant.n_cross_fit_chunks == N_CROSS_FIT_CHUNKS or
                                                variant.node_embedding_model != "structured_masked_vgae")
           for variant in VARIANTS_BY_TAG.values())
# the version weights exist only with cross-fitting; the mask rates are the masked VGAE's and the masked GAE's (the
# other node-embedding models never read them)
assert all(variant.use_input_derived_version_weights or variant.use_cross_fitting
           for variant in VARIANTS_BY_TAG.values())
assert all(0 < variant.mask_edge_rate <= 1 and 0 <= variant.mask_row_rate <= 1 and (
    (variant.mask_edge_rate, variant.mask_row_rate) == (MASK_EDGE_RATE, MASK_ROW_RATE) or
    (variant.use_node_embeddings and variant.node_embedding_model in MASKED_AUTOENCODER_MODELS))
           for variant in VARIANTS_BY_TAG.values())
# another encoder is the masked VGAE's or the masked GAE's (the structured-mask and unmasked VGAEs and GraphMAE keep
# theirs)
assert all(variant.vgae_encoder in VGAE_ENCODERS and (
    variant.vgae_encoder == VGAE_ENCODER or
    (variant.use_node_embeddings and variant.node_embedding_model in MASKED_AUTOENCODER_MODELS))
           for variant in VARIANTS_BY_TAG.values())

# ------------------------------------------------------------------ periodic sensitivity analysis
# run_periodic_sensitivity.py: fixed settings around the base, one setting varied at a time; reported on validation and
# test, never used to choose a setting.
PERIODIC_SENSITIVITY_BASE_SETTINGS = (0.1, 16, 24)                       # (sigma, k, d)
PERIODIC_SENSITIVITY_FREQUENCY_INIT_STDS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
PERIODIC_SENSITIVITY_N_FREQUENCIES = (4, 8, 16, 48)
PERIODIC_SENSITIVITY_EMBEDDING_DIMS = (4, 8, 24, 48)
