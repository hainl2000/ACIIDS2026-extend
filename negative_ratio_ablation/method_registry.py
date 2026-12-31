"""The methods run_ablation.py can run: their environments, commands and devices (standard library only).

Each method is one or more commands, run one after another from the repository root, in the Python of one of the
environments (python_paths/*.json maps an environment key to an interpreter; environments/*.yml define them on a CUDA
server). Every command reads the scheme from the environment variables of scheme_layout.build_scheme_environment and
writes <scheme>/results/<score method name>/<score method name>_<split>_seed<k>_fold<k>.{npz,json}.

    method            score files        environment(s)                        device
    cross_fitted_ldagm_masked_gae   (same name)   project   node embeddings on --device (CUDA ok)
        our model since 2026-12-29 (the paper's final model): masked GAE embeddings, 4 chunks per scenario, LDAGM
        width 64, embedding size 128 (REFERENCE_METHOD_NAME, config.REFERENCE_VARIANT_TAG)
    cross_fitted_ldagm_masked_gae_<suffix>   (same names)   project   as cross_fitted_ldagm_masked_gae
        the final model with one setting changed (component ablation, run_component_ablation.py)
    cross_fitted_ldagm  cross_fitted_ldagm  project                           node embeddings on --device (CUDA ok)
    cross_fitted_ldagm_without_degree_matched_training_negatives   (same name)    project   as cross_fitted_ldagm
        our model with its pair classifier trained 1:1 on the uniform training negatives only, as the baselines
    cross_fitted_ldagm_hidden_dim_<size>, cross_fitted_ldagm_node_embedding_dim_<size>   (same names)   project
        our model with its LDAGM width or its masked VGAE's output size changed (size ablation,
        run_dimension_ablation.py); as cross_fitted_ldagm
    hgcmlda           hgcmlda            hgcmlda                               --device (CUDA path untested here)
    vghb              vghb               vghb_features, then vghb_classify     CPU (TensorFlow uses a GPU it finds)
    garb              garb               garb                                  CPU
    gchirflda         gchirflda          project                               CPU
    hgcgan            hgcgan_paper       dgl                                   CPU (the authors' code has no CUDA)
    mmhgan            mmhgan             dgl                                   CPU (the authors' code has no CUDA)
    ldascgb           ldascgb            project (inputs), then ldascgb        CPU
    glalda            glalda_paper       dgl                                   CPU (DGL is the CPU build, as on the Mac)
    ldagm_original    ldagm_original     project; ldagm_prep for its inputs    CPU

Settings are those of the reported runs: HGCMLDA with 2 threads (its scores depend on the thread count), LDA-GARB with 2
OpenMP threads, LDA-VGHB with 2, GLALDA with early stopping (patience 30 on its selection AUC) and HGC-GAN, GLALDA in
their "paper" protocol (epoch chosen on test U, as their code). MVIGCN is left out (no published code).
"""
import os
from dataclasses import dataclass, field

REPOSITORY_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
GLALDA_EPOCH_PATIENCE = 30
LDAGM_ARCHIVED_INPUT_SPLITS = ("dataset1_v2026_leaf",)   # run_old_repo_ldagm_original.py: inputs read from the archive
# the last input run_fold reads for fold 5 with the "dataset2" hyper-parameters (2 networks) of every other split
LDAGM_LAST_INPUT_FILE_NAME = "A_5_2.npy"
# our model's variants (config.VARIANTS_BY_TAG tags), run by run_our_model.py under their own method names; both
# with LDAGM's epoch count chosen by early stopping (patience config.EARLY_STOPPING_PATIENCE) on a validation hold-out
# of the training pairs. A saved fold of another variant is run again (run_our_model.py checks the variant).
OUR_MODEL_VARIANT_TAG_BY_METHOD = {
    "cross_fitted_ldagm": "five_features_with_embeddings_test_reads_chunk_graph_mean_without_mirna_scores_with_early_stopping",
    "cross_fitted_ldagm_without_degree_matched_training_negatives":
        "five_features_with_embeddings_test_reads_chunk_graph_mean_without_mirna_scores_without_degree_matched_training_negatives_with_early_stopping",
}
FINAL_VARIANT_TAG = OUR_MODEL_VARIANT_TAG_BY_METHOD["cross_fitted_ldagm"]
# size ablation of our model (run_dimension_ablation.py): each size of one dimension (a Variant field), the other kept at
# the final model's value. hidden_dim: LDAGM's width, the size both branches are projected to and summed into;
# node_embedding_dim: the masked VGAE's output size. The final model (cross_fitted_ldagm) is the run of its own sizes
# (config.LDAGM_HIDDEN_DIM, config.EMBEDDING_DIM); every other size is the method cross_fitted_ldagm_<dimension>_<size>,
# of the variant <final variant tag>_<dimension>_<size> (config.VARIANTS_BY_TAG).
DIMENSION_ABLATION_SIZES = (32, 64, 128, 256, 512)
FINAL_MODEL_SIZE_BY_DIMENSION = {"hidden_dim": 50, "node_embedding_dim": 128}


def build_dimension_ablation_method_name(dimension_name, size):
    """Method of our model with one size changed: cross_fitted_ldagm_<dimension>_<size>, or cross_fitted_ldagm for
    the final model's own size."""
    if size == FINAL_MODEL_SIZE_BY_DIMENSION[dimension_name]:
        return "cross_fitted_ldagm"
    return f"cross_fitted_ldagm_{dimension_name}_{size}"


DIMENSION_ABLATION_METHOD_NAMES = tuple(
    build_dimension_ablation_method_name(dimension_name, size) for dimension_name in FINAL_MODEL_SIZE_BY_DIMENSION
    for size in DIMENSION_ABLATION_SIZES if size != FINAL_MODEL_SIZE_BY_DIMENSION[dimension_name])
OUR_MODEL_VARIANT_TAG_BY_METHOD.update({
    method_name: FINAL_VARIANT_TAG + method_name[len("cross_fitted_ldagm"):]
    for method_name in DIMENSION_ABLATION_METHOD_NAMES})
# the masked VGAE reference model (until 2026-12-29): the final model with early stopping at LDAGM width 64, its masked
# VGAE output size kept at 128 (config.MASKED_VGAE_REFERENCE_VARIANT_TAG), the size ablation's method
# cross_fitted_ldagm_hidden_dim_64
MASKED_VGAE_REFERENCE_METHOD_NAME = build_dimension_ablation_method_name("hidden_dim", 64)
# the reference model since 2026-12-29, the paper's final model (config.REFERENCE_VARIANT_TAG): the masked VGAE
# reference with the masked GAE (z = mu, no KL term) and 4 chunks per chunking scenario. Component ablation of it
# (run_component_ablation.py): each ablation method changes one setting of it: method <REFERENCE_METHOD_NAME>_<suffix>,
# variant <REFERENCE_VARIANT_TAG>_<suffix> (config.COMPONENT_ABLATION_CHANGES_BY_SUFFIX). The groups order the runs and
# the summary's tables; ldagm_width and node_embedding_size are its size ablation.
REFERENCE_METHOD_NAME = "cross_fitted_ldagm_masked_gae"
REFERENCE_VARIANT_TAG = "three_scores_with_masked_gae_embeddings"
OUR_MODEL_VARIANT_TAG_BY_METHOD[REFERENCE_METHOD_NAME] = REFERENCE_VARIANT_TAG
REFERENCE_LDAGM_HIDDEN_DIMS = (32, 128, 256, 512)        # config.COMPONENT_ABLATION_LDAGM_HIDDEN_DIMS (reference: 64)
REFERENCE_NODE_EMBEDDING_DIMS = (32, 64, 256, 512)       # config.COMPONENT_ABLATION_NODE_EMBEDDING_DIMS (reference: 128)
COMPONENT_ABLATION_SUFFIXES_BY_GROUP = {
    "cross_fitting": ("without_cross_fitting", "test_reads_graph_without_test_links"),
    "chunking_scenarios": ("without_pair_chunking", "without_row_chunking", "without_family_chunking",
                           "without_leaf_chunking", "equal_version_weights", "pair_chunking_only", "row_chunking_only",
                           "family_chunking_only", "leaf_chunking_only"),
    "pair_features": ("without_embeddings", "without_scores", "without_kronrls_gip_score",
                      "without_log_three_path_count", "without_mean_semantic_similarity", "with_mirna_scores"),
    "number_of_chunks": ("two_chunks", "three_chunks", "five_chunks"),
    "mask_edge_rate": ("mask_edge_rate_10_percent", "mask_edge_rate_20_percent", "mask_edge_rate_30_percent",
                       "mask_edge_rate_40_percent"),
    "mask_row_rate": ("mask_row_rate_20_percent", "mask_row_rate_30_percent", "mask_row_rate_40_percent",
                      "mask_row_rate_50_percent"),
    "input_masking": ("without_row_masking", "without_input_masking"),
    "embedding_encoder": ("with_gcn_encoder", "with_relational_gcn_encoder"),
    "training_negatives": ("without_degree_matched_training_negatives",),
    "node_embedding_objective": ("with_kl_term",),
    "ldagm_width": tuple(f"hidden_dim_{size}" for size in REFERENCE_LDAGM_HIDDEN_DIMS),
    "node_embedding_size": tuple(f"node_embedding_dim_{size}" for size in REFERENCE_NODE_EMBEDDING_DIMS),
}
# the groups whose variants train their own masked GAEs or VGAEs (other chunk graphs, other masks, another encoder,
# the KL term or another output size); the other groups read the reference model's cached node embeddings
COMPONENT_ABLATION_GROUPS_WITH_OWN_EMBEDDINGS = ("number_of_chunks", "mask_edge_rate", "mask_row_rate", "input_masking",
                                                 "embedding_encoder", "node_embedding_objective", "node_embedding_size")


def build_component_ablation_method_name(suffix):
    return f"{REFERENCE_METHOD_NAME}_{suffix}"


COMPONENT_ABLATION_METHOD_NAMES = tuple(build_component_ablation_method_name(suffix)
                                        for suffixes in COMPONENT_ABLATION_SUFFIXES_BY_GROUP.values()
                                        for suffix in suffixes)
OUR_MODEL_VARIANT_TAG_BY_METHOD.update({
    build_component_ablation_method_name(suffix): f"{REFERENCE_VARIANT_TAG}_{suffix}"
    for suffixes in COMPONENT_ABLATION_SUFFIXES_BY_GROUP.values() for suffix in suffixes})
ENVIRONMENT_KEYS = ("project", "hgcmlda", "garb", "vghb_features", "vghb_classify", "dgl", "ldascgb", "ldagm_prep")


@dataclass
class MethodCommand:
    """One command of a method: the environment key of its interpreter, the script and arguments after the
    interpreter, and extra environment variables. is_split_setup: run once per split for every scheme (the inputs do
    not depend on the test negatives), skipped when setup_done_path exists."""
    environment_key: str
    arguments: list
    environment: dict = field(default_factory=dict)
    is_split_setup: bool = False
    setup_done_path: str = ""


@dataclass
class Method:
    """runs_after: a method whose job on the same split (and fold) must end before this one starts (run_ablation.py),
    when both are run: the variant of our model then reads the node embeddings the final model cached, instead of
    training its own at the same time (on a GPU, two trainings need not give the same embeddings).
    runs_per_fold: run_ablation.py runs each fold as its own job (the folds of a split in parallel); False for a driver
    that runs a split's five folds in one call (HGC-GAN) or rebuilds the split's inputs at every call (LDA-SCGB).
    relative_cost: rough cost of a job, to start the long jobs first (it changes no result)."""
    name: str
    score_method_name: str
    is_cuda_capable: bool
    description: str
    runs_after: str = ""
    runs_per_fold: bool = True
    relative_cost: int = 1


METHODS = {method.name: method for method in (
    Method("cross_fitted_ldagm", "cross_fitted_ldagm", True,
           "our model: cross-fitted masked-VGAE embeddings + 3 scores, LDAGM pair classifier with early stopping on "
           "a validation hold-out of the training pairs", relative_cost=4),
    Method("cross_fitted_ldagm_without_degree_matched_training_negatives",
           "cross_fitted_ldagm_without_degree_matched_training_negatives", True,
           "our model, its pair classifier trained 1:1 on the uniform training negatives only (as the baselines)",
           runs_after="cross_fitted_ldagm", relative_cost=3),
    Method("hgcmlda", "hgcmlda", True, "HGCMLDA (2025), the authors' model and training step", relative_cost=3),
    Method("vghb", "vghb", False, "LDA-VGHB (2024): VGAE features (TensorFlow), snapml boosting", relative_cost=2),
    Method("garb", "garb", False, "LDA-GARB (2025): graph autoencoder (PyTorch port) + gradient boosting",
           relative_cost=2),
    Method("gchirflda", "gchirflda", False, "GCHIRFLDA (2022), ported from the authors' R scripts"),
    Method("hgcgan", "hgcgan_paper", False, "HGC-GAN (2023), paper protocol (epoch chosen on test U)",
           runs_per_fold=False),
    Method("mmhgan", "mmhgan", False, "MMHGAN (2024)", relative_cost=2),
    Method("ldascgb", "ldascgb", False, "LDA-SCGB (2025)", runs_per_fold=False),
    Method("glalda", "glalda_paper", False,
           f"GLALDA (2026), paper protocol, early stopping with patience {GLALDA_EPOCH_PATIENCE}", relative_cost=5),
    Method("ldagm_original", "ldagm_original", False, "LDAGM (2024), the authors' main.py settings", relative_cost=5),
)}


def _build_dimension_ablation_method(method_name):
    """The Method of a size-ablation run of our model. An LDAGM width reads the node embeddings the final model cached
    (the same plan and VGAEs): it runs after the final model's job on the same fold. A VGAE output size trains its own
    VGAEs (their cache files name the size)."""
    dimension_size_text = method_name[len("cross_fitted_ldagm_"):]
    if dimension_size_text.startswith("hidden_dim_"):
        return Method(method_name, method_name, True,
                      f"our model, LDAGM width {dimension_size_text[len('hidden_dim_'):]} (final model: 50)",
                      runs_after="cross_fitted_ldagm", relative_cost=3)
    return Method(method_name, method_name, True,
                  f"our model, masked VGAE output size {dimension_size_text[len('node_embedding_dim_'):]} "
                  f"(final model: 128)", relative_cost=4)


METHODS.update({method_name: _build_dimension_ablation_method(method_name)
                for method_name in DIMENSION_ABLATION_METHOD_NAMES})
def _build_component_ablation_method(group_name, suffix):
    """The Method of a component-ablation run of our model. It runs after the reference model's job on the same fold:
    most variants read its cached node embeddings, the others share its graph 0's masked GAE or nothing."""
    method_name = build_component_ablation_method_name(suffix)
    return Method(method_name, method_name, True,
                  f"our model (masked GAE reference), {suffix.replace('_', ' ')} (component ablation, {group_name})",
                  runs_after=REFERENCE_METHOD_NAME,
                  relative_cost=4 if group_name in COMPONENT_ABLATION_GROUPS_WITH_OWN_EMBEDDINGS else 2)


METHODS[REFERENCE_METHOD_NAME] = Method(
    REFERENCE_METHOD_NAME, REFERENCE_METHOD_NAME, True,
    "our model, the final model since 2026-12-29: masked GAE node embeddings (size 128), 4 chunks per chunking "
    "scenario, LDAGM width 64, early stopping", relative_cost=4)
METHODS.update({build_component_ablation_method_name(suffix): _build_component_ablation_method(group_name, suffix)
                for group_name, suffixes in COMPONENT_ABLATION_SUFFIXES_BY_GROUP.items() for suffix in suffixes})
N_FOLDS = 5
# the splits from the longest jobs to the shortest (the run of 2026-12-21 on the server; a random or cold-start split
# next to its leaf split, of the same size), to start the long jobs first
SPLITS_BY_DECREASING_COST = ("hgcmlda_dataset2_v2026_leaf", "hgcmlda_dataset2_v2026_random", "hgcmlda_dataset2_v2026_cs",
                             "hgcmlda_dataset2_completed_leaf", "hgcmlda_dataset2_leaf",
                             "hgcmlda_dataset1_v2026_leaf", "hgcmlda_dataset1_v2026_random", "hgcmlda_dataset1_v2026_cs",
                             "hgcmlda_dataset1_completed_leaf", "hgcmlda_dataset1_leaf",
                             "mndr_benchmark_v2026_leaf", "mndr_benchmark_v2026_random", "mndr_benchmark_v2026_cs",
                             "lncrnadisease_benchmark_v2026_leaf", "lncrnadisease_benchmark_v2026_random",
                             "lncrnadisease_benchmark_v2026_cs",
                             "dataset1_v2026_leaf", "dataset1_v2026_random", "dataset1_v2026_cs",
                             "dataset2_v2026_completed_leaf", "dataset2_v2026_leaf", "dataset2_v2026_random",
                             "dataset2_v2026_cs",
                             "mndr_benchmark_completed_leaf",
                             "mndr_benchmark_leaf", "lncrnadisease_benchmark_completed_leaf",
                             "lncrnadisease_benchmark_leaf")
DEFAULT_METHOD_ORDER = (REFERENCE_METHOD_NAME, "cross_fitted_ldagm", "cross_fitted_ldagm_without_degree_matched_training_negatives", "hgcgan", "mmhgan", "ldascgb", "gchirflda", "garb", "vghb", "hgcmlda",
                        "ldagm_original", "glalda")


def build_method_commands(method_name, split_name, seed_index, device, fold_numbers, python_by_environment,
                          old_repo_dir):
    """[MethodCommand] of one method on one split and seed. fold_numbers: 1-based folds, or empty for every fold (the
    HGC-GAN driver always runs the five folds in one call). device: "cpu", "cuda" or "cuda:<k>", used by the CUDA
    capable methods only. python_by_environment: {environment key: interpreter path} (for the commands that start
    another interpreter themselves). old_repo_dir: the old repo's copy, for the LDAGM setup check."""
    method_device = device if METHODS[method_name].is_cuda_capable else "cpu"
    fold_option = ["--folds", ",".join(str(fold_number) for fold_number in fold_numbers)] if fold_numbers else []
    fold_indices = [str(fold_number - 1) for fold_number in fold_numbers] or [None]
    seed_text = str(seed_index)
    if method_name in OUR_MODEL_VARIANT_TAG_BY_METHOD:
        return [MethodCommand("project", ["negative_ratio_ablation/run_our_model.py", split_name, "--scheme",
                                          "{scheme}", "--seeds", seed_text, "--device", method_device,
                                          "--method-name", method_name,
                                          "--variant", OUR_MODEL_VARIANT_TAG_BY_METHOD[method_name]] + fold_option)]
    if method_name == "hgcmlda":
        return [MethodCommand("hgcmlda", ["published_baselines/run_hgcmlda.py", split_name, "--seeds", seed_text] +
                              fold_option, {"BASELINE_N_THREADS": "2", "ACIIDS_BASELINE_DEVICE": method_device})]
    if method_name == "vghb":
        return [MethodCommand("vghb_features", ["published_baselines/run_vghb.py", "features", split_name, "--seeds",
                                                seed_text] + fold_option),
                MethodCommand("vghb_classify", ["published_baselines/run_vghb.py", "classify", split_name, "--seeds",
                                                seed_text] + fold_option, {"BASELINE_N_THREADS": "2"})]
    if method_name == "garb":
        return [MethodCommand("garb", ["published_baselines/run_garb.py", split_name, "--seeds", seed_text] +
                              fold_option, {"OMP_NUM_THREADS": "2"})]
    if method_name == "gchirflda":
        return [MethodCommand("project", ["published_baselines/run_gchirflda.py", split_name, "--seeds", seed_text] +
                              fold_option)]
    if method_name == "hgcgan":
        return [MethodCommand("dgl", ["published_baselines/run_old_repo_hgcgan.py", split_name, "paper", seed_text])]
    if method_name == "mmhgan":
        return [MethodCommand("dgl", ["published_baselines/run_old_repo_mmhgan.py", split_name, "paper", seed_text] +
                              ([fold_index] if fold_index is not None else []))
                for fold_index in fold_indices]
    if method_name == "ldascgb":
        return [MethodCommand("project", ["published_baselines/run_old_repo_ldascgb.py", split_name, seed_text] +
                              ([fold_index] if fold_index is not None else []),
                              {"ACIIDS_LDASCGB_PYTHON": python_by_environment["ldascgb"]})
                for fold_index in fold_indices]
    if method_name == "glalda":
        return [MethodCommand("dgl", ["published_baselines/run_old_repo_glalda.py", split_name, "paper", seed_text] +
                              ([fold_index] if fold_index is not None else []) +
                              [f"--epoch-patience={GLALDA_EPOCH_PATIENCE}"],
                              {"ACIIDS_BASELINE_DEVICE": method_device})
                for fold_index in fold_indices]
    if method_name == "ldagm_original":
        commands = []
        if split_name not in LDAGM_ARCHIVED_INPUT_SPLITS:
            commands.append(MethodCommand(
                "project", ["published_baselines/run_old_repo_ldagm_original.py", "build", split_name],
                {"ACIIDS_LDAGM_PREP_PYTHON": python_by_environment["ldagm_prep"]}, is_split_setup=True,
                setup_done_path=os.path.join(old_repo_dir, "cache", "ldagm_orig_build", "our_dataset", split_name,
                                             "A_encoder", LDAGM_LAST_INPUT_FILE_NAME)))
        commands += [MethodCommand("project", ["published_baselines/run_old_repo_ldagm_original.py", "run", split_name,
                                               seed_text] + ([fold_index] if fold_index is not None else []))
                     for fold_index in fold_indices]
        return commands
    raise ValueError(f"unknown method {method_name}; known: {', '.join(METHODS)}")
