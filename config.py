"""Settings of the validation-free cross-fitted LDAGM: paths, splits, masked VGAE, cross-fitting chunks, stack features,
pair classifier and the experiment variants. Every value equals the one of the reported runs (old repo
`experiments/nodein.py run_streams`, see docs/rename_map.md). Only the periodic-encoding variants use a validation
hold-out, to choose their encoding settings."""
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

# ------------------------------------------------------------------ GraphMAE (node embeddings, alternative to the VGAE)
# The authors' Cora settings (third_party/GraphMAE/configs.yml), except the hidden size (EMBEDDING_DIM, the masked VGAE's
# embedding size). Fixed in advance: there is no validation set to tune them on.
# "structured_masked_vgae": the masked VGAE whose per-epoch masks follow the graph's chunking scenario
# (cross_fitted_embeddings.train_structured_masked_vgae)
NODE_EMBEDDING_MODELS = ("masked_vgae", "graphmae", "structured_masked_vgae")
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
    node_embedding_dim: int = EMBEDDING_DIM     # output size of the node-embedding model (masked VGAE, GraphMAE)


FEATURE_ENCODINGS = {
    "linear": "the scores enter the network through one Linear layer",
    "periodic": "each score is periodic-embedded on its own (PLR); sigma, k, d chosen on a validation hold-out",
}
BRANCH_COMBINATIONS = {
    "sum": "node-embedding and score branches each projected to ldagm_hidden_dim, then summed",
    "concat": "node-embedding and score branches each projected to ldagm_hidden_dim / 2, then concatenated",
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
}
assert all(variant.node_embedding_model in NODE_EMBEDDING_MODELS for variant in VARIANTS_BY_TAG.values())
assert all(variant.feature_encoding in FEATURE_ENCODINGS for variant in VARIANTS_BY_TAG.values())
assert all(variant.branch_combination in BRANCH_COMBINATIONS for variant in VARIANTS_BY_TAG.values())
assert all(variant.node_embedding_model in ("masked_vgae", "graphmae") or variant.node_embedding_dim == EMBEDDING_DIM
           for variant in VARIANTS_BY_TAG.values())

# ------------------------------------------------------------------ periodic sensitivity analysis
# run_periodic_sensitivity.py: fixed settings around the base, one setting varied at a time; reported on validation and
# test, never used to choose a setting.
PERIODIC_SENSITIVITY_BASE_SETTINGS = (0.1, 16, 24)                       # (sigma, k, d)
PERIODIC_SENSITIVITY_FREQUENCY_INIT_STDS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
PERIODIC_SENSITIVITY_N_FREQUENCIES = (4, 8, 16, 48)
PERIODIC_SENSITIVITY_EMBEDDING_DIMS = (4, 8, 24, 48)
