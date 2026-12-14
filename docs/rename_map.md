# Rename map: `../ACIIDS2026` → this repo

Moved on 2026-12-10: the validation-free cross-fitted LDAGM with 5, 11 or 13 structural scores, with or without
cross-fitted node embeddings. In the old repo this is `experiments/nodein.py run_streams <variant>` (function
`run_fold_streams`), plus the core modules it calls (`data.py`, `stack.py`, `ldagm_branch.py`, `LDAGM.py`,
`build_eval_splits.py`, `config.py`). The move itself only renamed: its test logits were bit-identical to the old fold
caches (`compare_with_old_repo.py`, 2026-12-10, every difference 0). One change was made after that check (see the
last section), so the results now differ from the old ones by the noise of one training seed.

## Variant tags (`config.VARIANTS_BY_TAG`)

| Old tag | New tag |
|---|---|
| `sel5-mu` | `five_features_with_embeddings` |
| `sel5-nomu` | `five_features_without_embeddings` |
| `frxm20` | `eleven_features_with_embeddings` |
| `ab-nomu` | `eleven_features_without_embeddings` |
| `frm20` | `thirteen_features_without_embeddings` |
| (none) | `thirteen_features_with_embeddings` |

Old variant options → new: `feats` → `Variant.feature_set_name`; `cmu=True` → `use_node_embeddings=True`;
`no_mu=True` → `use_node_embeddings=False`. The options that every moved variant shares are now the only behaviour:
`free=True` (no validation), `ep=20` → `TRAINING_EPOCHS`, `sigma=1.0` → `KRONRLS_SIGMA`, `no_la=True` (no label
attention), `hand=True` with `alpha=0.0` (= the input-derived weights exactly), `align=True` (Procrustes rotation).

## Commands and files

| Old | New |
|---|---|
| `python experiments/nodein.py run_streams <variant> <split> <seed> [fold]` | `python run_cross_validation.py <variant> <split> [seed index] [fold number]` |
| `cache/nodein_<variant>_<split>_s<k>_f<k>.npz` (pickled dict `rec`) | `cache/cross_fitted_ldagm_<variant>_<split>_seed<k>_fold<k>.npz` (plain arrays) |
| `cache/vgae_mu/<sha1>.npy` | `cache/node_embeddings/masked_vgae_seed<k>_fold<k>_<sha1>.npy` (old cache not reused) |
| `logs/nodein/` | `logs/cross_fitted_ldagm/` |
| `rec["y"][t]`, `rec["noval"][t]` (t = U, D, H, MIX) | `<test set>_labels`, `<test set>_logits` (test set = `test_uniform`, `test_degree_matched`, `test_heuristic`, `test_mixed`) |
| `rec["theta"]["noval"][...]["weights" / "rho" / "s_new" / "n_graphs"]` | `version_weights`, `ancestor_closure_share`, `new_query_lncrna_share`, `n_graphs` |
| `rec["seconds"]` | `runtime_seconds` |

The dataset files keep their names (`interaction/lnc_di.csv`, `index/positive_ij.npy`, ...) and are read from
`../ACIIDS2026/our_dataset` (`config.DATASET_DIR`).

## `config.py`

| Old | New |
|---|---|
| `SEED` | `BASE_SEED` |
| `ldagm_branch.CACHE` | `CACHE_DIR` |
| hard-coded `./our_dataset` | `DATASET_DIR` |
| `build_eval_splits.DOID_OBO` | `DISEASE_ONTOLOGY_OBO_PATH` |
| `VAL_RATIO` | `VALIDATION_RATE` |
| `EMBED_DIM` | `EMBEDDING_DIM` |
| `VGAE_LR` | `VGAE_LEARNING_RATE` |
| `nodein.SCENARIOS = ("pair", "row", "fam", "leaf")` | `CHUNKING_SCENARIOS = ("pair", "row", "family", "leaf")` |
| `nodein.K_CHUNKS` | `N_CROSS_FIT_CHUNKS` |
| `stack.FEATURES` | `STACK_FEATURE_NAMES` (snake_case names) |
| `nodein.F11`, `nodein.SEL5`, all 13 | `FEATURE_INDICES_BY_SET_NAME["eleven_without_degrees" / "five_one_per_group" / "all_thirteen"]` |
| `QuantileTransformer(n_quantiles=1000)` | `QUANTILE_TRANSFORM_N_QUANTILES` |
| `LDAGM_LAYERS` | `LDAGM_N_LAYERS` |
| `DROP_RATE` | `DROPOUT_RATE` |
| `nodein.LR` (1e-3) | `LEARNING_RATE` (the old `config.LEARNING_RATE`, 3e-4, belonged to the final model's LDAGM branch) |
| `nodein.BATCH` (64) | `BATCH_SIZE` (the old `config.BATCH_SIZE`, 16, belonged to the LDAGM branch) |
| `nodein.TESTS = ("U", "D", "H", "MIX")` | `TEST_SET_NAMES`, `PAPER_LABEL_BY_TEST_SET` |
| `nodein.ST_VARIANTS` | `VARIANTS_BY_TAG` (dataclass `Variant`) |

`VGAE_HIDDEN_DIM`, `VGAE_EPOCHS`, `VGAE_KL_WEIGHT`, `MASK_EDGE_RATE`, `MASK_ROW_RATE`, `LDAGM_HIDDEN_DIM`,
`WEIGHT_DECAY` keep their names.

## `seeds.py`

| Old | New |
|---|---|
| `ldagm_branch.seed_all` | `seed_global_generators` |
| `SEED + 100 fold + 1 + 10000 s` | `compute_vgae_seed(fold_index, seed_index)` |
| `SEED + fold + 10000 s` | `compute_pair_classifier_seed` |
| `[SEED + 7 fold + 1000 s, 2026]` | `compute_cross_fit_seed` |
| `[SEED + 7 fold + 1000 s, 2027]` | `compute_version_draw_seed` |
| `SEED + fold` (`data.split_validation`) | `compute_validation_split_seed` |
| `1000 + fold` (MIX negatives) | `compute_mixed_negative_seed` |
| `SEED` (`data.degree_matched_negatives`) | `compute_degree_matched_negative_seed` |
| `random_state=0` (quantile transform) | `QUANTILE_TRANSFORM_SEED` |
| `s`, `fold`, `fold + 1` | `seed_index`, `fold_index`, `fold_number` |

## `dataset_files.py` (old `data.py`, `nodein.py`)

| Old | New |
|---|---|
| `data._dir` | `_split_dir` |
| `data.load_interactions` → `lnc_di, lnc_mi, mi_di` | `load_association_matrices` → `lncrna_disease_adjacency, lncrna_mirna_adjacency, mirna_disease_adjacency` (float64) |
| `context()["cols"]` | `load_disease_names` |
| `nodein.n_folds_of` | `load_n_folds` |
| `data.load_split` → `pos, pf, tr_pos, tr_negU, te_pos, te_negU` | `load_fold_pairs` → `FoldPairs(positive_fold_indices, train_positive_pairs, train_uniform_negative_pairs, test_positive_pairs, test_uniform_negative_pairs)` |
| `data.degree_matched_negatives`, `negD_all` | `load_degree_matched_negative_pairs` (`_draw_degree_matched_negative_pairs`), `degree_matched_negative_pairs` |
| in it: `deg_d`, `used`, `nonassoc`, `p`, `d2` | `disease_degrees`, `used_cell_mask`, `unlinked_cell_mask`, `disease_weights`, `disease_index` |
| `data.split_validation`: `pre`, `pm`, `nm`, `parts` | `_split_off_validation_pairs`: `validation_groups`, `validation_positive_mask`, `validation_negative_mask`, `fit_and_validation_parts` |
| `data.fold_sets` → `sets` `{fit, val, U, D, H, MIX: (pos, neg)}` | `build_pairs_by_set` → `(pairs_by_set, labels_by_set)`, keys `train` (= old `fit` then `val`), `test_uniform`, `test_degree_matched`, `test_heuristic`, `test_mixed` |
| `fit_pos2`, `val_pos2` and their assert | dropped (`_`): the positives of the second call are the same |
| `nodein.fold_inputs(dataset, fold, hide_val=False)` → `x` | `build_graph_without_test_links` → `HeterogeneousGraph` |
| `x["lnc_di"]`, `x["lnc_mi"]`, `x["mi_di"]` | `.lncrna_disease_adjacency`, `.lncrna_mirna_adjacency`, `.mirna_disease_adjacency` |
| `x["lnc_func"]`, `x["lnc_gip"]`, `x["di_semantic"]`, `x["di_gip"]`, `x["mi_func"]`, `x["mi_gip"]` | `.lncrna_pbpa_similarity`, `.lncrna_gip_similarity`, `.disease_semantic_similarity`, `.disease_gip_similarity`, `.mirna_functional_similarity`, `.mirna_gip_similarity` |
| `tp`, `ty` (= `vstack([pairs["fit"], pairs["val"]])`) | `pairs_by_set["train"]`, `labels_by_set["train"]` |

## `similarities.py` (old `data.py`)

| Old | New |
|---|---|
| `data.gip_similarity`, inner `kernel(X)`: `sq`, `gamma`, `K` | `compute_lncrna_disease_gip_similarities`, `_compute_gip_kernel(profiles)`: `squared_norms`, `inverse_bandwidth`, `kernel` |
| `data.pbpa_similarity(di_sim, rna_di)`: `sets`, `S`, `block` | `compute_pbpa_similarity(disease_semantic_similarity, lncrna_disease_adjacency)`: `known_disease_masks`, `pbpa_similarity`, `semantic_block` |
| `data.fast_pbpa(sem, Y)`: `Mx`, `T`, `cnt`, `den` | `compute_vectorized_pbpa_similarity`: `best_similarity_to_known_diseases`, `summed_best_similarities`, `lncrna_degrees`, `degree_sums` |
| `data.fuse(F, G)` | `fuse_similarities(first_similarity, second_similarity)` |
| `data.mirna_jaccard(LM)` → `LJ`: `B`, `inter`, `uni`, `J` | `compute_lncrna_mirna_jaccard_similarity` → `lncrna_mirna_jaccard_similarity`: `binary_adjacency`, `shared_mirna_counts`, `union_mirna_counts`, `jaccard_similarity` |

## `disease_ontology.py` (old `build_eval_splits.py`, `stack.py`, `nodein.py`)

| Old | New |
|---|---|
| `obonet.read_obo(DOID_OBO)` → `G` | `load_disease_ontology_graph` → `disease_ontology_graph` |
| `build_eval_splits.ancestor_matrix(cols, G)` → `A`: `Gi`, `idx` | `build_disease_ancestor_matrix(disease_names, disease_ontology_graph)` → `disease_ancestor_matrix`: `is_a_graph`, `disease_index_by_name` |
| `stack.family_groups(Y, cols, G)`: `ds`, `H`, `name`, `groups` | `build_disease_family_groups`: `known_disease_indices`, `family_graph`, `known_disease_index_by_name`, `disease_family_groups` |

## `masked_vgae.py` (old `ldagm_branch.py`)

| Old | New |
|---|---|
| `VGAE` (`hidden`, `mu`, `log_var`), forward `h` | `MaskedVGAE` (`hidden_layer`, `mu_layer`, `log_var_layer`), forward `hidden_activations` |
| `association_mask(L, D, M)` | `build_association_block_mask(n_lncrnas, n_diseases, n_mirnas)` |
| `train_masked_vgae(A, dims, seed)`: `edges`, `is_ld`, `drop`, `rows`, `h`, `A_in`, `scored`, `target`, `n_pos`, `recon`, `kl`, `opt`, `n` | `train_masked_vgae(heterogeneous_adjacency, n_lncrnas, n_diseases, n_mirnas, vgae_seed)`: `edge_node_ids`, `lncrna_disease_edge_mask`, `hidden_edge_mask`, `hidden_row_lncrna_ids`, `hidden_edge_node_ids`, `masked_input_adjacency`, `scored_mask`, `targets`, `n_positive_targets`, `reconstruction_loss`, `kl_loss`, `optimizer`, `n_nodes` |
| `encode(model, A)` | `compute_node_embeddings(model, heterogeneous_adjacency)` |
| `zscore(X)`: `sd` | `standardize_columns(matrix)`: `column_stds` |
| `masked_vgae_mu` | inlined in `cross_fitted_embeddings.compute_graph_node_embeddings` |

## `cross_fitted_embeddings.py` (old `nodein.py`, `data.py`)

| Old | New |
|---|---|
| `data.assemble(lnc_sim, di_sim, mi_sim, lnc_di, lnc_mi, mi_di)` → `A` | `assemble_heterogeneous_adjacency(...)` → `heterogeneous_adjacency` |
| `node_features(x, fold, s)` | `compute_graph_node_embeddings(graph, vgae_seed)` |
| `cached_node_features(x, fold, s)` | `load_or_compute_graph_node_embeddings(graph, fold_index, seed_index)` |
| `xg = dict(x, lnc_di=Yg, lnc_func=..., lnc_gip=..., di_gip=...)` | `build_graph_without_chunk(graph, adjacency_without_chunk)` |
| `chunk_node_features(x, graphs, fold, s, memo, align=True)`: `memo`, `out`, `U, _, Vt` | `compute_cross_fitted_node_embeddings(graph_without_test_links, graph_adjacencies, fold_index, seed_index)`: `embeddings_by_adjacency_bytes`, `aligned_embeddings_by_graph`, `_compute_procrustes_rotation` |
| `emb` (G, N, E); `mu` outside the VGAE | `node_embeddings_by_graph`; `node_embeddings` |

## `stack_features.py` (old `stack.py`, `nodein.py`)

| Old | New |
|---|---|
| `eig_psd(K)`: `lam, U` | `compute_psd_eigendecomposition(kernel)`: `eigenvalues, eigenvectors` |
| `kronrls(el, ed, Y, sigma)`: `lam, U`; `gam, V`; `G` | `compute_kronrls_scores(lncrna_eigendecomposition, disease_eigendecomposition, lncrna_disease_adjacency, sigma)`: `lncrna_eigenvalues, lncrna_eigenvectors`; `disease_eigenvalues, disease_eigenvectors`; `eigenvalue_products` |
| `kernels(Y, SEM)`, `kern` | `build_kronrls_kernel_pairs`: `lncrna_pbpa_kernel`, `lncrna_gip_kernel`, `disease_semantic_kernel`, `disease_gip_kernel` |
| `inv = lambda v: ...` | `_compute_safe_reciprocals(values)` |
| `_gip(X)`: `g` | `_compute_gip_cf_kernel(profiles)`: `inverse_bandwidth` |
| `path_maps(Y, LM, MD, SEM, LJ)` | `compute_path_feature_maps(lncrna_disease_adjacency, lncrna_mirna_adjacency, mirna_disease_adjacency, disease_semantic_similarity, lncrna_mirna_jaccard_similarity)` |
| `dl, dd` (raw); `dm` | `lncrna_degrees, disease_degrees`; `mirna_degrees` |
| `P3, RA3`; `M2, RA2`; `MIL` | `three_path_counts, three_path_resource_allocation`; `mirna_path_counts, mirna_path_resource_allocation`; `shared_mirna_lncrna_profile` |
| `maxsem, meansem` | `max_semantic_similarity, mean_semantic_similarity` |
| `GL, GD`; `cf_l, cf_d` | `lncrna_gip_cf_kernel, disease_gip_cf_kernel`; `gip_cf_lncrna_scores, gip_cf_disease_scores` |
| `feature_maps(Y, SEM, LM, MD, LJ, sig)`: `kr`, `dl, dd` (log) | `compute_stack_feature_maps(..., kronrls_sigmas)`: `kronrls_score_maps`, `log_lncrna_degrees, log_disease_degrees` |
| `nodein.version_features(...)`: `memo`, `maps`, `X`, `E` | `compute_feature_maps_by_graph` (`feature_maps_by_adjacency_bytes`, `feature_maps_by_graph`) + `build_train_features_by_version` (`train_features_by_version`); `E` → `test_features_by_set` in `run_cross_validation.run_fold` |
| `sig` | `kronrls_sigmas` |

## `chunk_cross_fitting.py` (old `nodein.py`)

| Old | New |
|---|---|
| `PAIR, ROW, FAM, LEAF` | `PAIR_SCENARIO_INDEX, ROW_SCENARIO_INDEX, FAMILY_SCENARIO_INDEX, LEAF_SCENARIO_INDEX` |
| `units_of(Y, cols, G, A)` → `{pos, g_lnc, g_cells, g_idx, leaves}` | `build_removal_units` → `RemovalUnits(positive_cell_indices, family_group_lncrna_indices, family_group_cell_indices, cell_family_group_indices, leaf_cell_indices)` |
| `draws(...)` → `dr` `{scen, row, pair, fam, leaf, neg}` | `draw_chunk_uniforms` → `chunk_uniforms` `ChunkUniforms(lncrna_scenario_uniforms, lncrna_row_chunk_uniforms, positive_cell_chunk_uniforms, family_group_chunk_uniforms, leaf_cell_chunk_uniforms, train_pair_chunk_uniforms)` |
| `chunk_of(u, K)` | `_compute_chunk_indices(uniforms, n_chunks)` |
| `scenario_of(u, pi)`: `p`, `nz`, `cum` | `_assign_scenario_indices(lncrna_scenario_uniforms, scenario_probabilities)`: `probabilities`, `possible_scenario_indices`, `cumulative_probabilities` |
| `chunks(Y, pairs, y, units, dr, pi, K, A)` (generator) | `build_chunk_graphs(...)` (list) |
| in it: `l, d` | `train_lncrna_indices, train_disease_indices` |
| `scen`; `row`, `leaf_row`; `row_ch` | `lncrna_scenario_indices`; `row_scenario_lncrna_mask`, `leaf_scenario_lncrna_mask`; `lncrna_row_chunks` |
| `cell`; `sel`; `csel`, `gc` | `pair_or_family_cell_chunks`; `pair_scenario_cell_mask`; `family_scenario_cell_mask`, `family_scenario_cell_indices` |
| `lsel`, `lv`, `lch`; `neg_ch`; `is_pos` | `leaf_scenario_leaf_mask`, `leaf_scenario_leaf_cell_indices`, `leaf_chunks`; `negative_pair_chunks`; `positive_pair_mask` |
| `Yc`; `M`; `keep`; `MA`; `free`; `removed`; `m_neg` | `adjacency_without_chunk`; `kept_leaf_adjacency`; `kept_leaf_cell_indices`; `kept_leaf_ancestor_mask`; `excluded_negative_cell_mask`; `removed_cell_mask`; `used_negative_mask` |
| `hierarchy_closure(Y, A)` → `rho`: `anc` | `compute_ancestor_closure_share` → `ancestor_closure_share`: `positive_ancestor_mask` |
| `query_lncrnas(sets)`, `s_new` | `compute_new_query_lncrna_share` → `new_query_lncrna_share` |
| `mci_weights(rho, s_new)`: `w` | `compute_input_derived_version_weights` → `version_weights` |
| `mci_inputs` (graph part): `graphs`, `gid`, `W`, `used`, `P`, `th` | `build_cross_fitting_plan` → `CrossFittingPlan(graph_adjacencies, used_train_pair_mask, graph_indices_by_version, version_probabilities, version_weights, ancestor_closure_share, new_query_lncrna_share)`; `W` → `weight_by_pair_and_version` |
| `K` | `n_chunks` |

## `cross_fitted_ldagm.py` (old `nodein.py`)

| Old | New |
|---|---|
| `NodeIn` (label attention off) | `CrossFittedLDAGM` |
| `emb`; `embed`; `hidden`; `aggregate`; `predict`; `feat_in` | `node_embeddings_by_graph`; `embedding_projection`; `hidden_layers`; `aggregate_layers`; `output_layer`; `feature_projection` |
| `att_l`, `att_d`, `rel` (never used) | removed (see the last section) |
| `node_emb(g, i, offset)` | indexing of `node_embeddings_by_graph` in `forward` |
| `forward(l, d, g, fv=...)`: `ft`, `mem`, `x`, `agg_` | `forward(lncrna_indices, disease_indices, graph_indices, pair_features)`: `layer_input`, `hidden_state`, `aggregated_state` |
| `batches(n, shuffle)`: `idx` | `_build_batches(n_pairs, shuffle)`: `pair_order` |
| `draw_versions(P, rng)`: `cum` | `draw_versions(version_probabilities, rng)`: `cumulative_probabilities` |
| `train_streams(model, ld, gid, P, y, Fv, rng, epochs=20)`: `opt`, `rows`, `v`, `g`, `f`, `ytr` | `train_cross_fitted_ldagm(model, train_pairs, train_labels, graph_indices_by_version, version_probabilities, train_features_by_version, version_draw_rng)`: `optimizer`, `pair_row_indices`, `drawn_versions`, `graph_indices`, `drawn_features`, `train_label_tensor` |
| `scores_streams(model, P, Fe)` + `pair_tensors(pairs, n_lnc)` | `predict_pair_logits(model, pairs, pair_features)` |

## `run_cross_validation.py` (old `nodein.py`)

| Old | New |
|---|---|
| `context(dataset)` → `ctx` `{negD, cols, G, A}` | `build_split_context` → `split_context` `SplitContext(disease_names, disease_ontology_graph, disease_ancestor_matrix, degree_matched_negative_pairs)` |
| `run_fold_streams(dataset, fold, s, ctx, variant)` → `rec` | `run_fold(variant_tag, split_name, fold_index, seed_index, split_context)` → `fold_result` |
| `qt`, `Xq`, `Eq`, `nf` | `quantile_transformer` (`_quantile_normalize`), `normalized_train_features_by_version`, `normalized_test_features_by_set`, `n_features` |

## Not moved (no part of the moved variants)

Label attention and its neighbour tables (`LabelAttention`, `tensors_of`, `graph_views`, `topk`), the validation
protocol and early stopping, the KronRLS sigma choice (`stack.choose_sigmas`, `loo_kronrls`), declared chunking and the
`alpha` mix, query groups, hard negatives, EMA, ranking loss, test-time chunk averaging, context normalisation, the GBM
and stack streams, stream dropout, the linear head, extra nets, and the whole-graph VGAE run of the variants without
embeddings (its output was replaced by zeros).

## Kept on purpose (same pairs, chunks and scores as the old runs)

- The training pairs are ordered as in the reported runs (old fit pairs, then old validation pairs), so the old
  validation split (`_split_off_validation_pairs`) still decides the order. The order sets each negative's random chunk
  and the batches.
- Two PBPA implementations: `compute_pbpa_similarity` (reference loop, VGAE input) and
  `compute_vectorized_pbpa_similarity` (KronRLS kernels); they differ by about 1e-15.
- Two GIP kernels: `similarities._compute_gip_kernel` (bandwidth from the summed squared norms) and
  `stack_features._compute_gip_cf_kernel` (from their mean); they can differ in the last bit.

## Changes after the move

- 2026-12-10, at the user's request: the old model's unused label-attention layers (`att_l`, `att_d`, `rel`) are no
  longer built. The old model built them before the layers it used, which drew random numbers, so the LDAGM network now
  starts from other initial weights (and its dropout masks and batch order follow). The fold caches made before this
  change were deleted and regenerated; the node-embedding caches are unaffected.
- 2026-12-14, at the user's request: the cold-start share s of the version weights no longer reads the test pairs.
  It was the share of the test pairs' lncRNAs without a known link (`compute_new_query_lncrna_share` →
  `new_query_lncrna_share`); it is now the share of all the graph's lncRNAs without a known link
  (`compute_unlinked_lncrna_share` → `unlinked_lncrna_share`, also the fold-result key), and
  `build_cross_fitting_plan` lost its `test_pairs_by_set` argument. Every lncRNA without a link is queried by the test
  pairs in all 15 folds, so only the denominator changed (s drops by 0.006-0.013). The chunk graphs, hence the
  node-embedding caches, are unchanged. The fold results made before this change were moved to
  `cache/fold_results_with_test_query_lncrna_share/` (summaries: `logs/cross_fitted_ldagm/summaries_with_test_query_lncrna_share/`).
- 2026-12-14, at the user's request: a third node-embedding model, `structured_masked_vgae`
  (`cross_fitted_embeddings.train_structured_masked_vgae`), with the variants
  `{five,eleven,thirteen}_features_with_structured_mask_embeddings`. Every graph still has its own VGAE (a chunk
  graph's VGAE never sees that chunk's links), but each epoch hides a fresh 1/N_CROSS_FIT_CHUNKS share of the graph's
  removal units of its own chunking scenario (graph 0: the version weights as a per-lncRNA mixture) instead of 50% of
  the association edges + the rows of 10% of the lncRNAs; the input's PBPA (vectorised) and GIP are recomputed without
  the hidden links. Support: `build_chunk_graphs(..., chunk_indices=None)` (builds only the listed chunks; default
  unchanged), `chunk_cross_fitting.build_scenario_probabilities_by_graph`, `seeds.compute_structured_mask_seed`
  (stream 2028). The `masked_vgae` path is unchanged (graph 0 embeddings recomputed = cached file, bit-identical).
- 2026-12-14, at the user's request: periodic encoding of the scores (PLR of Gorishniy et al., NeurIPS 2022), module
  `periodic_feature_embedding.py` (`PeriodicFeatureEmbedding`, `PeriodicEncodingSettings`), with the variants
  `five_features_{with,without}_embeddings_periodic_encoding` (`Variant.feature_encoding = "periodic"`; default
  `"linear"`, the old behaviour). Each score x_j becomes ReLU(W_j [sin(2 pi c_j x_j), cos(2 pi c_j x_j)] + b_j), and
  the 5 embeddings, concatenated, replace the scores at the input of `feature_projection`. sigma, k and d are chosen per
  fold, one at a time, on a validation hold-out of 20% of each label's used training pairs
  (`run_cross_validation.choose_periodic_encoding_settings`, candidates `config.PERIODIC_*_CANDIDATES`, hold-out seed
  `seeds.compute_periodic_validation_split_seed`, stream 2029): the network is fitted on the other training pairs, and
  a validation pair is scored on the graphs of its versions, where its own link is hidden
  (`cross_fitted_ldagm.predict_expected_version_logits`). Then the network is fitted on every training pair. New
  fold-result keys: `tried_periodic_settings` (rows sigma, k, d), `tried_periodic_settings_validation_auc`,
  `chosen_periodic_settings`, `n_validation_pairs`. The linear path is unchanged: `five_features_with_embeddings` and
  `five_features_without_embeddings` rerun on dataset2_v2026 fold 1 gave the cached test logits exactly.
  Run: `run_periodic_encoding_variants.sh`.
- 2026-12-14, at the user's request: concatenation instead of the sum of the two branches.
  `Variant.branch_combination` (`"sum"` default, or `"concat"`: each branch projected to `ldagm_hidden_dim / 2`, then
  concatenated) and `Variant.ldagm_hidden_dim` (default `LDAGM_HIDDEN_DIM`); variants
  `five_features_with_embeddings_hidden_dim_100` (sum, width 100: the control for the width),
  `five_features_with_embeddings_concatenated_hidden_dim_50` (25 + 25) and
  `five_features_with_embeddings_concatenated_hidden_dim_100` (50 + 50). The choice between them uses the validation
  hold-out only: `run_cross_validation.py validation <variant> <split> <seed> <fold>` →
  `cache/cross_fitted_ldagm_validation_<variant>_<split>_seed<k>_fold<k>.npz` (`holdout_validation_auc`). `run_fold`
  was split into `build_fold_inputs` (`FoldInputs`), `build_validation_holdout` (`ValidationHoldout`),
  `compute_holdout_validation_auc` and `predict_test_logits_by_set`, without changing the computation: the cached test
  logits of `five_features_{with,without}_embeddings` and `five_features_without_embeddings_periodic_encoding`
  (dataset2_v2026 fold 1) were reproduced exactly. Run: `run_branch_combination_variants.sh`.
- 2026-12-14, at the user's request: `run_periodic_sensitivity.py` (+ `run_periodic_sensitivity_folds.sh`), periodic
  encoding at fixed settings around `PERIODIC_SENSITIVITY_BASE_SETTINGS`, one setting varied at a time; validation and
  test AUC per setting, reported only. Results: `cache/periodic_sensitivity/`,
  `logs/cross_fitted_ldagm/periodic_sensitivity_<base variant>.csv`.
- 2026-12-14, at the user's request: power-of-two branch sizes for the concatenation, variants
  `five_features_with_embeddings_concatenated_hidden_dim_{64,128,256,512}` (each branch projected to 32, 64, 128, 256).
  `LDAGM_HIDDEN_DIM = 50` itself comes unchanged from the old repo (no recorded reason; the LDAGM authors' `main.py`
  uses 40 for dataset1 and 20 for dataset2). Run: `run_variants_with_validation.sh <variant tags>` (test run and
  validation AUC of each tag; generalises `run_branch_combination_variants.sh`).
- 2026-12-14, at the user's request: the node-embedding model's output size as a variant setting,
  `Variant.node_embedding_dim` (default `EMBEDDING_DIM` = 128; masked VGAE and GraphMAE), passed through
  `compute_cross_fitted_node_embeddings`, `load_or_compute_graph_node_embeddings`, `compute_graph_node_embeddings`,
  `masked_vgae.train_masked_vgae` and `graphmae_without_dgl.train_graphmae` (`embedding_dim` argument; GraphMAE: the
  encoder output, GRAPHMAE_N_HEADS heads of embedding_dim / GRAPHMAE_N_HEADS). Another size enters the cache hash and
  the file name (`cache/node_embeddings/<model>_embedding_dim<d>_seed<k>_fold<k>_<sha1>.npy`); the default keeps the
  old names, checked on dataset2_v2026 fold 1: `five_features_with_embeddings` read the existing caches and gave the
  cached test logits exactly, `five_features_with_graphmae_embeddings` read the existing GraphMAE caches (no new file).
  Variants `five_features_with_graphmae_embeddings_node_embedding_dim_{32,64,256}` (sum, width 50),
  `five_features_with_graphmae_embeddings_concatenated_hidden_dim_100` and its `_node_embedding_dim_{32,64,256}`.
  Run: `run_graphmae_embedding_dims.sh <split names>`.
- 2026-12-14, at the user's request, for runs on other machines: the data now ship with the repository.
  `data/our_dataset/{dataset2_v2026,dataset1_v2026_leaf,dataset2_v2026_leaf}` are copies of
  `../ACIIDS2026/our_dataset/<split>` and `data/doid.obo` of `../NKHTrẻ2026/Dataset/doid.obo` (checked identical with
  `diff -r` / `cmp`); `config.DATASET_DIR` and `config.DISEASE_ONTOLOGY_OBO_PATH` default to them and read the
  environment variables `ACIIDS_DATASET_DIR` and `ACIIDS_DISEASE_ONTOLOGY_OBO_PATH` first. Checked:
  `five_features_{with,without}_embeddings` on dataset2_v2026 fold 1 gave the cached test logits exactly and read the
  existing node-embedding caches. New: `requirements.txt`, `README.md`, `.gitignore`, and `run_experiments.py` (every
  variant on every split in parallel, with a run log, one log per job, the summaries, `validation_summary.csv` and the
  results archive `results_<run id>.tar.gz`). `LDAGM.py` got a comment naming its source (code unchanged).
- 2026-12-14, at the user's request: the node-embedding models can train on a GPU. `config.EMBEDDING_DEVICE`
  (environment variable `ACIIDS_EMBEDDING_DEVICE`, `run_experiments.py --device`; default `"cpu"`) is passed as
  `device` to `masked_vgae.train_masked_vgae`, `cross_fitted_embeddings.train_structured_masked_vgae` and
  `graphmae_without_dgl.train_graphmae` (the GraphMAE port's `edge_softmax`, `GATConv.forward` and
  `build_message_passing_graph` create their tensors on the inputs' device); the embeddings come back on the CPU. On
  CUDA the training runs under `torch.use_deterministic_algorithms(True, warn_only=True)` with
  `CUBLAS_WORKSPACE_CONFIG=:4096:8`. A non-CPU device enters the embedding cache hash and file name
  (`<model>[_embedding_dim<d>]_cuda_seed<k>_fold<k>_<sha1>.npy`); fold and validation results record
  `embedding_device`, and their file names (and the periodic sensitivity ones) end in `_<device type>` for the
  variants with node embeddings (`run_cross_validation.build_device_suffix`). The pair classifier stays on the CPU. Checked: retraining graph 0 of dataset2_v2026 fold 1 on the
  CPU gave the cached embeddings exactly (masked VGAE, structured-mask VGAE, GraphMAE; default cache keys unchanged),
  and the three models ran on Apple's MPS GPU (3 epochs, embedding sizes 128 and 32). Not tested on CUDA here.
  `run_experiments.py --folds` runs chosen folds only.
- 2026-12-14: `requirements.txt` asks for `torch>=2.8` instead of `torch==2.15.0`, so a GPU image keeps its CUDA build.
  Checked with torch 2.8.0 (and the pinned numpy, pandas, scikit-learn): the masked VGAE and structured-mask VGAE
  retrained on the CPU gave the cached embeddings exactly; the classifier's test logits differ (fold 1 of dataset2_v2026,
  `five_features_with_embeddings`: AUC U 0.9400 / D 0.7243 / H 0.7634 / MIX 0.8043 against 0.9401 / 0.7237 / 0.7628 /
  0.8037); the three embedding models ran on MPS.
- 2026-12-14: GPU slots in `run_experiments.py`. Each job with node embeddings first runs
  `run_cross_validation.py embeddings <variant> <split> <seed> <fold>` (new `run_embedding_fold`, with
  `compute_fold_node_embeddings` shared with `build_fold_inputs`) while it holds one of `--n-gpu-jobs` slots (default
  8; with `--device cpu` there are `--n-jobs` slots), then its classifier commands without a slot (`JobScheduler`). This
  bounds the GPU memory (about 1-1.5 GB per training process, so 32 at once would not fit a 24 GB card) and keeps the
  other workers on the classifier meanwhile. Tested on MPS with one slot and on the CPU.
- 2026-12-14: `run_experiments.py` runs a job's classifier commands in parallel once its embeddings are cached (one
  log per command: `jobs/<job>/<index>_<command>.log`), and starts the masked-VGAE jobs first, then GraphMAE, then the
  structured-mask VGAE (`EMBEDDING_MODEL_START_RANK`). Measured on an RTX 3090 + 32 vCPU (torch 2.8.0): GraphMAE 20 s
  per graph (one process, GPU about 62% busy while training), classifier commands about 88 s each (about 2.4 times
  the Apple M1 Pro's), so a job's 30-odd commands in sequence left most vCPUs idle at the end of a run.
