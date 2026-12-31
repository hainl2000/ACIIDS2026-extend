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
- 2026-12-15, at the user's request: the MCI chunking without the pair scenario. `Variant.excluded_chunking_scenarios`
  (default `()`, the old behaviour), passed to `chunk_cross_fitting.build_cross_fitting_plan` and
  `compute_input_derived_version_weights` (`excluded_chunking_scenarios` argument): an excluded scenario gets weight 0
  before the final normalisation, so the others are renormalised (w_v / (1 - w_pair)) and it gets no chunk graphs.
  Variants `five_features_{with,without}_embeddings_without_pair_chunking`. On dataset1_v2026_leaf the pair weight is
  already 0 (rho = 1), so the weights, the plan and the results are those of `five_features_{with,without}_embeddings`;
  only the two Zhou splits were run (logs `logs/cross_fitted_ldagm/run_without_pair_chunking_<split>_fold<k>.log`).
  Checked: `five_features_{with,without}_embeddings` rerun on dataset2_v2026 fold 1 gave the cached test logits exactly.
- 2026-12-15, at the user's request: the test pairs can read the chunk graphs' node embeddings instead of graph 0's.
  `Variant.test_node_embedding_source` (one of `config.TEST_NODE_EMBEDDING_SOURCES`; default
  `"graph_without_test_links"`, the old behaviour). With `"chunk_graph_mean"`, `run_cross_validation.build_fold_inputs`
  appends `cross_fitted_embeddings.compute_chunk_graph_mean_node_embeddings` (the weighted mean, in float64, of the
  rotated chunk-graph embeddings; weights from the new `chunk_cross_fitting.compute_chunk_graph_weights`: each
  scenario's version weight split evenly over its chunk graphs, graph 0 weight 0) as a last slice of
  `node_embeddings_by_graph`, never drawn in training, and the test pairs read it (`FoldInputs.test_embedding_graph_index`,
  new `graph_index` argument of `cross_fitted_ldagm.predict_pair_logits`, default 0). Graph 0's embeddings still fix
  the Procrustes rotation, and the test scores still come from graph 0. Variant
  `five_features_with_embeddings_test_reads_chunk_graph_mean` (logs
  `logs/cross_fitted_ldagm/run_test_reads_chunk_graph_mean_<split>.log`); README count of variants 28 -> 31.
  Checked: `five_features_{with,without}_embeddings` rerun on dataset2_v2026 fold 1 gave the cached test logits exactly.
- 2026-12-15, at the user's request: the ablations of the chunk-graph-mean model. Renamed
  `cross_fitted_embeddings.compute_chunk_graph_mean_node_embeddings(node_embeddings_by_graph, chunk_graph_weights)` ->
  `compute_weighted_mean_node_embeddings(node_embeddings_by_graph, graph_weights)` (it now also takes the all-graph
  weights); in `run_cross_validation.build_fold_inputs`, `chunk_graph_mean_node_embeddings` -> `test_node_embeddings`.
  New `chunk_cross_fitting.compute_all_graph_weights` (graph 0 1 / n_graphs, the chunk graphs the rest in the
  `compute_chunk_graph_weights` proportions), `config.TEST_NODE_EMBEDDING_SOURCES["all_graph_mean"]`, feature set
  `config.FEATURE_INDICES_BY_SET_NAME["no_scores"]` (`[]`; `run_cross_validation._quantile_normalize` returns empty
  arrays unchanged, and `build_validation_holdout` reshapes with explicit sizes, since `reshape(-1, 0)` fails). Variants `five_features_with_embeddings_test_reads_all_graph_mean`,
  `node_embeddings_only_test_reads_chunk_graph_mean` and
  `five_features_with_embeddings_test_reads_chunk_graph_mean_without_{pair,row,family,leaf}_chunking` (on
  dataset1_v2026_leaf the pair weight is already 0, so `..._without_pair_chunking` equals the base there). README count
  of variants 31 -> 37. Checked: `five_features_with_embeddings` and
  `five_features_with_embeddings_test_reads_chunk_graph_mean` rerun on dataset2_v2026 fold 1 gave the cached test
  logits exactly.
- 2026-12-15, at the user's request: variant
  `five_features_with_embeddings_test_reads_chunk_graph_mean_without_pair_and_family_chunking` (only row and leaf
  chunking, their weights renormalised to sum to 1); README count of variants 37 -> 38. No rename.
- 2026-12-15, at the user's request: the cold-start lncRNA splits `dataset1_v2026_cs` and `dataset2_v2026_cs`, copied
  unchanged from `../ACIIDS2026/our_dataset/` into `data/our_dataset/` and added to `config.SPLITS` ("Fu cold-start
  lncRNA", "Zhou cold-start lncRNA"). `run_experiments.py --splits all` still runs the three main splits only
  (`SPLIT_NAMES`); `run_cross_validation.py <variant> all`, `compare_with_old_repo.py` and
  `run_periodic_sensitivity.py` now loop over five splits (the last two skip splits without results). No rename.
- 2026-12-15, at the user's request: variants
  `five_features_with_embeddings_test_reads_chunk_graph_mean_{pair,row,family,leaf}_chunking_only` (one chunking
  scenario kept, weight 1); README count of variants 38 -> 42. `chunk_cross_fitting.compute_input_derived_version_weights`
  now asserts that at least one scenario is kept, and when every kept scenario has weight 0 from rho and s (only pair
  kept where rho = 1) the kept scenarios share the weight evenly instead of dividing by zero; the weights of every
  earlier variant are unchanged. No rename.
- 2026-12-15, at the user's request: `config.Variant.n_cross_fit_chunks` (default `N_CROSS_FIT_CHUNKS` = 5) and the
  `n_chunks` argument of `chunk_cross_fitting.build_cross_fitting_plan` (default `config.N_CROSS_FIT_CHUNKS`; passed by
  both callers in `run_cross_validation.py`). Checked: the default plan equals the plan built with `n_chunks=5`
  (dataset2_v2026 fold 1). The structured-mask VGAE still draws its masks with `N_CROSS_FIT_CHUNKS`; a config assert
  keeps it out of variants with another number of chunks. Variants
  `five_features_with_embeddings_test_reads_chunk_graph_mean{,_without_family_chunking,_pair_chunking_only,_row_chunking_only,_leaf_chunking_only}_three_chunks`;
  README count of variants 42 -> 47. No rename.
- 2026-12-15, at the user's request: the same five variants with 2 and 4 chunks per scenario
  (`..._two_chunks`, `..._four_chunks`); README count of variants 47 -> 57. No rename.
- 2026-12-15, at the user's request: leave-one-score-out of the five scores. Feature sets
  `config.FEATURE_INDICES_BY_SET_NAME["five_one_per_group_without_<score name>"]` (one per score) and
  `"five_one_per_group_with_degrees"` (the five + log lncRNA and disease degrees); variants
  `five_features_with_embeddings_test_reads_chunk_graph_mean_without_<score name>`,
  `five_features_and_degrees_with_embeddings_test_reads_chunk_graph_mean` and
  `five_features_and_degrees_without_embeddings`; README count of variants 57 -> 64. No rename.
- 2026-12-15, at the user's request: leave-one-group-out of the five scores. Feature sets
  `config.FEATURE_INDICES_BY_SET_NAME["five_one_per_group_without_structural_scores"]` (without kronrls_gip_score and
  log_three_path_count), `"five_one_per_group_without_mirna_scores"` (without log_mirna_path_count and
  shared_mirna_lncrna_profile), `"structural_scores_only"`, `"mirna_scores_only"` and `"semantic_score_only"`; variants
  `five_features_with_embeddings_test_reads_chunk_graph_mean_without_{structural,mirna}_scores` and
  `{structural_scores,mirna_scores,semantic_score}_with_embeddings_test_reads_chunk_graph_mean`; README count of
  variants 64 -> 69. No rename.
- 2026-12-16, at the user's request: tree-ensemble pair classifiers in place of LDAGM. New module
  `ensemble_pair_classifiers.py` (random forest, LightGBM, XGBoost; one row per (training pair, drawable version)
  weighted by the version probability; settings `config.RANDOM_FOREST_PARAMS`, `LIGHTGBM_PARAMS`, `XGBOOST_PARAMS`,
  fixed in advance). New field `config.Variant.pair_classifier` (default `"ldagm"`, one of `config.PAIR_CLASSIFIERS`);
  `run_cross_validation.predict_test_logits_by_set` and `compute_holdout_validation_auc` branch on it, the LDAGM path
  unchanged. Variants `three_features_with_embeddings_test_reads_chunk_graph_mean_{random_forest,lightgbm,xgboost}`
  (feature set `five_one_per_group_without_mirna_scores`); their fold results keep the pipeline's
  `cross_fitted_ldagm_` file prefix. requirements: lightgbm 4.7.0, xgboost 3.2.0. CLAUDE.md: `lightgbm` and `xgboost`
  added to the allowed abbreviations. README count of variants 69 -> 72. No rename.
- 2026-12-16, at the user's request: context normalisation of the scores (the old SCF-LG's `ctx=True`, `nodein.py
  version_features`). New field `config.Variant.use_context_normalization` (default False) and
  `stack_features.build_context_normalized_feature_maps` (old inline `zr`, `zc` -> `row_z_scores`, `column_z_scores`;
  offset 1e-9 -> `CONTEXT_STD_OFFSET`); `run_cross_validation.build_fold_inputs` applies it to the variant's scores on
  every graph, the default path unchanged. Variant
  `three_features_with_context_normalization_with_embeddings_test_reads_chunk_graph_mean` (9 score inputs). README
  count of variants 72 -> 73.
- 2026-12-16, at the user's request: the ablation without cross-fitting (the old `nochunk=True`, `nodein.py
  nochunk_inputs`, SCF-LG's `hfcg-nocf`). New field `config.Variant.use_cross_fitting` (default True),
  `chunk_cross_fitting.build_plan_without_cross_fitting` (graph 0 alone, one version of weight 1) and
  `run_cross_validation.build_variant_cross_fitting_plan` (both former `build_cross_fitting_plan` calls go through it;
  checked: the cross-fitted path reproduces the saved logits of dataset2_v2026 fold 1).
  `build_scenario_probabilities_by_graph` loops over the plan's version columns instead of
  `len(CHUNKING_SCENARIOS)` (the same for every cross-fitted plan).
  Variant `three_features_with_embeddings_without_cross_fitting`. README count of variants 73 -> 74.
- 2026-12-16, at the user's request: the published baselines HGCMLDA, LDA-VGHB, LDA-GARB, GCHIRFLDA and MVIGCN, their
  datasets and their runs on dataset1_v2026_leaf / dataset2_v2026_leaf (U / D / H / MIX). New module `leaf_splits.py`,
  a port of the old repo's `build_eval_splits.py` `build_leaf` + `heuristic_negatives` (renamed only):
  `build_leaf` -> `build_leaf_split` (returns a `LeafSplit`; writing split off into `write_leaf_split_index`),
  `heuristic_negatives` -> `draw_heuristic_negative_pairs`, `ancestor_matrix` -> `build_disease_ancestor_matrix_from_doids`
  (also takes diseases without a DOID and repeated DOIDs), `auc` -> `compute_rank_auc`; inside: `Y0` ->
  `labelled_adjacency`, `Y` -> `completed_adjacency`, `A` -> `disease_ancestor_matrix`, `implicit` ->
  `implicit_positive_mask`, `pos` -> `positive_pair_indices`, `posidx` -> `positive_row_by_cell`, `leaves` ->
  `leaf_pair_indices`, `leaf_fold` -> `leaf_fold_indices`, `ind` -> `build_indicator_matrix`, `closure` ->
  `build_ancestor_closure`, `off` -> `convert_to_node_ids`, `pf` / `nidx` -> `positive_fold_indices` /
  `negative_fold_indices`, `free` -> `free_pair_masks`, `Ytr` / `Ytrs` -> `training_adjacency` / `training_adjacencies`,
  `Yfit` -> `fit_adjacency`, `val` -> `validation_groups`, `neg` -> `negative_pair_indices`, `negD` ->
  `degree_matched_negative_indices`, `negH` -> `heuristic_negative_rows`, `S` / `S1` / `S2` / `S3` ->
  `heuristic_scores` / `three_path_counts` / `mirna_path_counts` / `max_semantic_similarity`, `TOP` ->
  `HEURISTIC_TOP_RATE`, `K` -> `N_LEAF_SPLIT_FOLDS`, `VAL_RATIO` -> `LEAF_SPLIT_VALIDATION_RATE`. Checked:
  `published_baselines/build_paper_dataset_splits.py --check-old-splits` rebuilds every index file, the split report and
  the completed lnc_di.csv of dataset1_v2026_leaf and dataset2_v2026_leaf bit for bit. New folder `published_baselines/`
  (datasets: `paper_datasets.py`, `build_paper_dataset_splits.py` -> data/paper_datasets/, `compute_paper_dataset_statistics.py`
  -> logs/paper_datasets/; runs: `build_fold_arrays.py`, `fold_arrays.py`, `published_code.py`, `run_<method>.py`,
  `summarize_published_baselines.py` -> logs/published_baselines/). The baselines' own code keeps its authors' names.
  CLAUDE.md: the baselines' method names, `mesh`, `mndr`, `lncrnadisease`, `svd`, `nmf`, `gcn`, `gat`, `knn`, `gmm`,
  `mxnet`, `rmsprop` added to the allowed abbreviations. No rename of existing code.
- 2026-12-16, at the user's request: a miRNA layer for the four MeSH-named published datasets (lncrnadisease_benchmark,
  mndr_benchmark, hgcmlda_dataset1, hgcmlda_dataset2), which ship none. New module
  `published_baselines/public_mirna_links.py`: miRNA nodes = the union of the miRNA families of our dataset1_v2026 and
  dataset2_v2026 (513 families, Fu's family-key convention), links from ENCORI hg38 (clipExpNum >= 1) and HMDD v4.0 with
  the name matching of the old repo's build_updated_datasets.py (ported, renamed: `load_hgnc` ->
  `load_hgnc_symbol_canonicalizer`, `canon` -> `canonicalize_symbol`, `mir_key` -> `compute_mirna_family_key`, `MIR` ->
  `MIRNA_NAME_PATTERN`, `MIN_CLIP` -> `MIN_CLIP_EXPERIMENT_COUNT`). `PaperDataset.mirna_layer` (new field);
  `build_paper_dataset_splits.attach_public_mirna_layer`; the dataset folders gain provenance/lnc_mi_edges.csv,
  provenance/mi_di_edges.csv and build_report.txt. Their leaf splits were rebuilt: folds, U and D negatives unchanged
  (drawn before H), H negatives changed (the miRNA-path heuristic now has paths). compute_paper_dataset_statistics.py:
  miRNA columns. No rename of existing code.
- 2026-12-16, at the user's request: our final model (`five_features_with_embeddings_test_reads_chunk_graph_mean_without_mirna_scores`)
  on the leaf splits of the four MeSH-named published datasets (`ACIIDS_DATASET_DIR=./data/paper_datasets`). New
  `dataset_files.has_disease_doid_table` and `dataset_files.load_disease_doids` (basic/disease.csv with name, doid,
  doid_mapping_rule); `run_cross_validation.build_split_context` takes such a split's Disease-Ontology structure from
  its DOIDs (`disease_names` = the DOID or "unmapped:<published name>", ancestor matrix from
  `leaf_splits.build_disease_ancestor_matrix_from_doids`). Our splits keep the old code path: checked, disease names,
  ancestor matrix and degree-matched negatives equal the old ones on dataset1_v2026_leaf, dataset2_v2026_leaf,
  dataset2_v2026, dataset1_v2026_cs and dataset2_v2026_cs. No rename.
- 2026-12-17, at the user's request: the nine published baselines on lncrnadisease_benchmark_leaf and
  mndr_benchmark_leaf (seed 0). The five of published_baselines/ through build_fold_arrays.py (with
  ACIIDS_DATASET_DIR=./data/paper_datasets) and their run_*.py. The old repo's four through its own runners, the two
  splits linked into ../ACIIDS2026/our_dataset/ (symlinks; checked: the old loader's U / D / H / MIX test pairs equal
  ours): HGC-GAN (`run_hgcgan.py run <split> paper|val 0`, base env), LDA-SCGB (`run_ldascgb.py build`, `run <split>
  0 <fold>`), original LDAGM (new `published_baselines/run_old_repo_ldagm_original.py`: sandbox inputs with basic/ in
  the notebook's format, upstream "dataset2" hyper-parameters). MMHGAN fails on these splits (its training graph gets
  13 lncRNA nodes more than its graph: not fixed). summarize_published_baselines.py: split names on the command line,
  and the old repo's baselines (OLD_REPO_BASELINES, read from ../ACIIDS2026/logs). No rename.
- 2026-12-17: MMHGAN fixed and the nine baselines run on hgcmlda_dataset1_leaf as well (seed 0). New
  `published_baselines/run_old_repo_mmhgan.py`: the old runner plus change 8, the hard-coded case-study disease node
  251 of their train.py set to the last disease on datasets with at most 251 diseases (those edges are never trained on
  nor read; on Fu, Zhou and hgcmlda_dataset1 the code is unchanged), one process per fold. Diff written to
  ../ACIIDS2026/logs/mmhgan/case_disease_<split>.diff.
- 2026-12-17, at the user's request: the test scores of the old repo's four baselines are saved, for ROC / PR curves,
  on dataset1_v2026_leaf, dataset2_v2026_leaf, lncrnadisease_benchmark_leaf, mndr_benchmark_leaf and
  hgcmlda_dataset1_leaf (seed 0). New `published_baselines/old_repo_baselines.py` (shared by the drivers:
  `load_old_repo_script`, moved from run_old_repo_ldagm_original.py and now registering the module in sys.modules;
  `back_up_old_repo_result` copies an old runner's json to `../ACIIDS2026/logs/<method>/before_score_rerun/` before a
  rerun overwrites it; `save_old_repo_fold_scores` checks that the saved scores give the old runner's AUC), new
  `run_old_repo_hgcgan.py` and `run_old_repo_ldascgb.py`; `run_old_repo_mmhgan.py` (`load_mmhgan_runner` ->
  `old_repo_baselines.load_old_repo_script("run_mmhgan")`) and `run_old_repo_ldagm_original.py` save scores, skip the
  folds whose scores exist, and take a fold index. `run_old_repo_ldagm_original.py` now gives the upstream "dataset2"
  hyper-parameters to paper splits only (before: to whatever split it was given, which would have given Fu's splits
  Zhou's settings; it had only been run on paper splits) and builds an old-repo split with
  `build_ldagm_original_inputs.build`. Score files: `cache/published_baselines/<method>/`, method names
  `hgcgan_validation` (old runner protocol "val"), `hgcgan_paper`, `mmhgan`, `ldascgb`, `ldagm_original`.
  `fold_arrays.FOLD_INPUT_DIR` and `RESULT_CACHE_DIR` are now absolute (`fold_arrays.REPOSITORY_ROOT`), since the
  drivers run from ../ACIIDS2026. LDA-SCGB: numpy's global generator is seeded with the runner's fold seed before
  run_fold, because their svds call draws its starting vector from it and the old runner's runs differ from each other
  (three runs of one fold: MIX AUC 0.6985, 0.7060, 0.7044); its seed-0 results change accordingly. CLAUDE.md:
  abbreviations `hgcgan`, `mmhgan`, `ldascgb`.
- 2026-12-17, at the user's request: HGC-GAN's "val" protocol (epoch chosen on validation) is dropped from the
  comparison: `summarize_published_baselines.OLD_REPO_BASELINES` no longer lists ("hgcgan", "val", ...); HGC-GAN is
  reported with the "paper" protocol only (its code's own: epoch chosen on test U). Its earlier results stay in
  ../ACIIDS2026/logs/hgcgan/*_val_s*.json (not deleted); `run_old_repo_hgcgan.py` still accepts val.
- 2026-12-17, at the user's request: `published_baselines/run_hgcmlda.py` runs hgcmlda_dataset2_leaf (the authors' own
  Dataset2) with their data_and_code_for_Dataset2/ folder and its settings: 1600 epochs, beta 0.04, K_neigs [14] (and
  their Module.py without the two unused Conv1d layers). `TRAINING_EPOCHS`, `KNN_NEIGHBOUR_COUNTS` ->
  `HGCMLDA_PARAMS_BY_CODE_FOLDER[<folder>]["training_epochs" | "knn_neighbour_counts"]` (with "beta", checked against
  their param.py); new `CODE_FOLDER_BY_SPLIT`, `DEFAULT_CODE_FOLDER`, `choose_code_folder`;
  `import_hgcmlda_modules(code_folder)`, `predict_hgcmlda_scores(..., hgcmlda_params)`; the result json gains
  "code_folder". Every other split keeps Dataset1's folder and settings: checked, lncrnadisease_benchmark_leaf fold 1
  seed 0 gives the saved scores bit for bit with BASELINE_N_THREADS=2, the setting of every HGCMLDA run so far (with 1
  thread the scores differ by up to 0.02, AUC by up to 0.0014: the thread count changes the order of float sums).
- 2026-12-19, at the user's request: ablation of the VGAE masking. `masked_vgae.train_masked_vgae` gains
  `use_input_masking` (default True, the unchanged masked VGAE); with False nothing is hidden: the input is the whole
  adjacency every epoch and the loss scores every entry of the association blocks (plain VGAE), with the same encoder,
  decoder, loss, settings and seed. Its local `masked_input_adjacency` -> `input_adjacency` (the masked copy, or the
  adjacency itself without masking). New node-embedding model `"unmasked_vgae"` in `config.NODE_EMBEDDING_MODELS`
  (`cross_fitted_embeddings`: trained by `train_masked_vgae(..., use_input_masking=False)`, VGAE seed, hash key
  `unmasked_vgae_seed<k>`, cache files `cache/node_embeddings/unmasked_vgae_seed<k>_fold<k>_<hash>.npy`;
  `run_experiments.EMBEDDING_MODEL_START_RANK` 0) and variant
  `five_features_with_unmasked_vgae_embeddings_test_reads_chunk_graph_mean_without_mirna_scores` (the final model
  with only `node_embedding_model` changed). README count of variants 74 -> 75. Checked: the masked VGAE retrained after
  the edit gives the cached embeddings of dataset2_v2026_leaf fold 1 (graph 0 and chunk graphs 1 and 7) bit for bit.
  Runs: logs/cross_fitted_ldagm/unmasked_vgae_runs/ (six leaf splits, one at a time).
- 2026-12-19, at the user's request: GLALDA (Ma et al., IEEE TCBB 2026) on dataset1_v2026_leaf and
  dataset2_v2026_leaf. New `published_baselines/run_old_repo_glalda.py` (base env, DGL 2.2): runs the old repo's
  `experiments/run_glalda.py` (authors' scripts/train_eval.py unmodified, size literals replaced for Zhou's sizes), builds
  its inputs when missing, one process per fold; hooks: `install_score_recorder` wraps `run_glalda.aupr` (called once per
  evaluation set per epoch, then once per test set on the degree rule) and saves the chosen epoch's scores as
  `cache/published_baselines/glalda_paper/` (protocol "paper": epoch chosen on test U, as their code; method names
  `glalda_paper`, `glalda_validation`); `install_positional_encoding_cache` (default; `--without-positional-encoding-cache`
  turns it off) computes their `laplacian_positional_encoding` (dense scipy eigh of the N x N Laplacian, called in every
  forward on the never-changing fold graph) once per graph. Checked on dataset1_v2026_leaf fold 1: the scores of the
  first 4 epochs are identical bit for bit with and without the cache; 5.45 s instead of about 10 s per epoch (with 4
  torch threads instead of the runner's 1: 6.74 s per epoch and scores off by up to 3e-3, so the runner's 1 thread is
  kept). `summarize_published_baselines.OLD_REPO_BASELINES` gains ("glalda", "paper", ...). CLAUDE.md: abbreviation
  `glalda`. README: the command and the method name.
- 2026-12-19, at the user's request: GLALDA stops early instead of training the authors' fixed 999 epochs.
  `run_old_repo_glalda.install_epoch_patience` (option `--epoch-patience=N`, used with 10) replaces the `range` name of
  their train_eval module, through `importlib.util.module_from_spec`, so that only their `for epoch in range(1, 1000)`
  yields epoch numbers until N epochs in a row fall below the best selection AUC; `chosen_epoch` stays the first best
  epoch among those run, and the result json records `epoch_patience`. The rule is the one in HGC-GAN's own code
  (cache/hgcgan_orig/train.py), so both baselines stop the same way. This lowers GLALDA's numbers: on
  dataset1_v2026_leaf fold 1 it keeps epoch 6 (test U 0.9123, MIX 0.7755) where 999 epochs reached U 0.9325 at epoch
  108. Also new: `install_old_repo_working_directory` wraps `run_glalda.sizes`, because run() chdirs into the fold's run
  directory and then calls sizes(), which reads our_dataset/ through relative paths and raised FileNotFoundError there
  (no GLALDA fold had ever been run to its end: ../ACIIDS2026/logs/glalda/ held no result).
- 2026-12-20, at the user's request: new folder `negative_ratio_ablation/` runs our model and nine baselines (MVIGCN
  left out) on test-negative schemes, 1:x test negatives per test positive and a chosen heuristic top rate, saving every
  test score; built for a Linux server with an NVIDIA L40S (CUDA untested: no NVIDIA GPU here). New modules:
  `scheme_layout.py` (scheme names `ratio_<x>_heuristic_top_<percent>[_without_training_negatives]` and folders under
  `cache/negative_ratio_ablation/<scheme>/`, `build_scheme_environment`), `test_negative_schemes.py` (the scheme's test
  negatives on top of the split's own: `build_free_pair_mask` rebuilds leaf_splits' free pairs from index/leaves.npy,
  `draw_uniform_negative_indices`, `draw_degree_matched_negative_rounds`, `draw_heuristic_negative_rounds` = the rule
  of `leaf_splits.draw_heuristic_negative_pairs` with a top-rate argument, `draw_mixed_negative_pairs`; then the scheme's
  fold inputs with `build_fold_arrays`), `method_registry.py`, `run_ablation.py`, `run_our_model.py`,
  `summarize_ablation.py`, `check_reference_reproduction.py`, `prepare_external_code.py`, `package_for_server.sh`,
  `environments/`, `python_paths/`. Changes to existing code, defaults unchanged: `fold_arrays.FOLD_INPUT_DIR` /
  `RESULT_CACHE_DIR` read `ACIIDS_FOLD_INPUT_DIR` / `ACIIDS_RESULT_CACHE_DIR`; `dataset_files.build_pairs_by_set` reads
  the test negatives from `ACIIDS_TEST_NEGATIVE_DIR` when set (new `load_scheme_test_negative_pairs`,
  `TEST_NEGATIVE_DIR_VARIABLE`); `old_repo_baselines` gains `install_test_negative_scheme` (the old repo's
  `data.load_split` / `data.fold_sets` return the scheme's test negatives), `redirect_old_runner_outputs` (an old
  runner's LOGS / RUNS under `ACIIDS_OLD_REPO_RUN_DIR`), `override_runner_setting` (`run_ldascgb.OLD_ENV` from
  `ACIIDS_LDASCGB_PYTHON`, `build_ldagm_original_inputs.BASE_PY` from `ACIIDS_LDAGM_PREP_PYTHON`), `is_cuda_requested`,
  used by the five old-repo drivers; `run_old_repo_glalda.load_glalda_runner` (with `ACIIDS_BASELINE_DEVICE=cuda` their
  train_eval.py keeps cuda:0: `keep_torch_device` replaces `install_cpu_device`); `run_hgcmlda.py`: the Tensor.cuda
  stand-in now depends on the requested device (`ACIIDS_BASELINE_DEVICE`, default cpu) instead of
  `torch.cuda.is_available()` (on a GPU server the old condition mixed CPU parameters with .cuda(0) noise), and
  `predict_hgcmlda_scores(..., device)` moves the model and its inputs as their main_experiments.py does (`.to(cpu)` is
  a no-op: unchanged on the CPU). CLAUDE.md: abbreviations `cpu`, `gpu`, `cuda`. `.gitignore`:
  `negative_ratio_ablation/external/` (the authors' code: none of the nine repositories has a license and this
  repository is public) and the server archive. Found while building it: the split's own rules let a test negative be
  a training negative of the fold (uniform test negatives excepted for the training uniform ones): on
  dataset1_v2026_leaf fold 1, 663 of 1381 heuristic, 118 uniform, 113 degree-matched test negatives;
  `--exclude-training-negatives` builds schemes without these overlaps.
- 2026-12-21, at the user's request: the clean 1:1 test sets (scheme
  `ratio_1_heuristic_top_10_without_training_negatives`) built for the six leaf splits. New argument
  `test_negative_schemes.draw_heuristic_negative_rounds(..., test_indices=None)`: with one round, the test index of
  each test positive, whose heuristic turn (test index % 3 first) its draw takes. The redraw of an overlapping
  heuristic negative passes the rows it replaces, so the new negative keeps the heuristic turn of the one it replaces;
  before, it took the turn of its position among the redrawn rows. Default unchanged (reference scheme and 1:x rounds
  identical).
  Then, at the user's request, the repeated test negatives dropped: option `--drop-repeated-negatives` of
  `test_negative_schemes.py` and `run_ablation.py` (scheme suffix `_without_repeated_negatives`), argument
  `is_dropping_repeated_negatives` of `scheme_layout.build_scheme_name` / `is_reference_scheme` and of
  `test_negative_schemes.build_split_test_negatives` / `write_split_test_negatives`, new
  `test_negative_schemes.find_first_occurrence_rows`, report key `dropped_repeated_pairs_by_set`. The clean scheme is
  `ratio_1_heuristic_top_10_without_training_negatives_without_repeated_negatives`.
  Then, at the user's request, MIX without repeats and splits skipped when they cannot give 1:x: new
  `test_negative_schemes.draw_distinct_mixed_negative_pairs` (with `--drop-repeated-negatives`: the D third, then the H
  third among the pairs not drawn yet, then the U third likewise, U filling any shortfall; exactly 1:x),
  `remove_split_scheme_files`, option `--max-shortfall-rate` of `test_negative_schemes.py` and `run_ablation.py`
  (argument `max_shortfall_rate` of `build_split_test_negatives` / `write_split_test_negatives`, which now returns
  (scheme name, is_skipped)), report keys `shortfall_by_set`, `mixed_negatives_filled_by_uniform`,
  `max_shortfall_rate`, `max_fold_shortfall_rate`, `is_skipped`; `scheme_layout.DEFAULT_MAX_SHORTFALL_RATE` (0.02),
  `SKIPPED_SPLIT_EXIT_CODE` (3), `load_test_negative_report`; `run_ablation.prepare_scheme_split` returns
  "prepared" / "skipped" / "failed" (new `describe_skipped_split`); `summarize_ablation` lists the skipped splits.
- 2026-12-21, at the user's request: `aciids_negative_ratio_ablation_server.tar.gz` (the authors' code and the four
  published datasets) is committed with Git LFS (`.gitattributes`) on ablation-test, so that the server gets it with
  git lfs pull; `.gitignore` no longer lists it. The repository stays public.
- 2026-12-21: `environments/create_server_environments.sh` installs with pip inside the activated environment (new
  `install_into_environment`) instead of `conda run`, whose output only appeared when the install ended, so the
  server showed nothing for minutes; an environment that exists is kept and completed, so a stopped run can resume.
- 2026-12-21: DGL's wheel index data.dgl.ai no longer resolves (NXDOMAIN, from the Mac and the server), so
  `create_server_environments.sh` installs DGL 2.2.0 (torch 2.2, CUDA 12.1) from the dglteam conda channel (label
  th22_cu121) with `--no-deps`, plus psutil, requests, tqdm and torchdata 0.7.1 (`--no-deps`), as on the Mac.
  Then the CPU build (label th22_cpu): the CUDA build's graphbolt needs libnvrtc.so.12 on the loader path, which pip's
  torch does not put there. `method_registry`: glalda is no longer CUDA capable (CPU, as on the Mac).
  `check_server_environments.sh`: no DGL graph moved to the GPU; snapml's version from importlib.metadata (snapml
  has no `__version__`). `import dgl` also loads yaml and pydantic (graphbolt): pyyaml 6.0.1 and pydantic 2.12.5, the
  Mac's versions, added to the dgl environment. The garb environment gets optuna 3.6.1 (LDA-GARB's
  `main.robustxgb_binary` tunes XGBoost with it; the Mac's conda_garb has it), and the check imports it.
  `run_ablation.py`: stops at the start when an interpreter path still names an unset variable (CONDA_ENVS_DIR not
  exported), and a command that cannot start counts as a failed job (exit `COMMAND_NOT_STARTED_EXIT_CODE` = 127)
  instead of ending the run with a traceback.
- 2026-12-21, at the user's request: our model trained 1:1 as the baselines, an ablation of the degree-matched
  training negatives. New `Variant.use_degree_matched_training_negatives` (default True) and variant
  `five_features_with_embeddings_test_reads_chunk_graph_mean_without_mirna_scores_without_degree_matched_training_negatives`:
  the pair classifier learns from the training positives and uniform negatives only; the cross-fitting plan, chunk
  graphs, node embeddings (same cache files) and test reading keep every training pair, so this is the only
  difference from the final variant. New `dataset_files.build_train_degree_matched_negative_mask` (the D rows of
  build_pairs_by_set's "train" pairs), `chunk_cross_fitting.build_plan_restricted_to_train_pairs`;
  `run_cross_validation.build_fold_inputs` keeps `embedding_cross_fitting_plan` for the embeddings and the test
  chunk-graph weights. README count of variants 75 -> 76. Ablation: method
  `cross_fitted_ldagm_without_degree_matched_training_negatives` (`method_registry.OUR_MODEL_VARIANT_TAG_BY_METHOD`,
  in DEFAULT_METHOD_ORDER), `run_our_model.py --method-name`. Checked on the Mac: the final variant's logits on
  lncrnadisease_benchmark_leaf fold 1 stay bit-identical to the reported ones; the new variant trains its classifier
  on 980 pairs (490 + 490) instead of 1470 and reads the cached node embeddings.
  Then `method_registry.Method.runs_after` (the variant: "cross_fitted_ldagm") and, in `run_ablation.py`,
  `run_method_on_split` (the old body of `run_job`) and `job_done_events`: when both run, the variant's job on a split
  waits for the final model's job on that split, so it reads the node embeddings the final model cached instead of
  training its own at the same time (on a GPU two trainings need not agree); such jobs are queued after every other
  job, so they seldom wait.
- 2026-12-21, at the user's request: early stopping for LDAGM, patience 20. New `config.EARLY_STOPPING_PATIENCE`
  (20), `EARLY_STOPPING_MAX_EPOCHS` (200), `Variant.early_stopping_patience` (default 0 = TRAINING_EPOCHS, no
  validation), variants `..._without_mirna_scores_with_early_stopping` and
  `..._without_degree_matched_training_negatives_with_early_stopping` (README count 76 -> 78);
  `run_cross_validation.choose_early_stopping_epoch_count` (fit on the fit pairs of `build_validation_holdout`,
  validation AUC after every epoch, stop after the patience, best epoch count), `predict_test_logits_by_set(...,
  n_epochs)`, fold result keys `n_training_epochs`, `early_stopping_validation_auc_by_epoch`;
  `cross_fitted_ldagm.train_cross_fitted_ldagm(..., stop_after_epoch=None)`. `method_registry.OUR_MODEL_VARIANT_TAG_BY_METHOD`
  now maps both our methods to the early-stopping variants; `run_our_model.FINAL_VARIANT_TAG` likewise, and a fold
  saved with another variant (its json's "variant") is run again. Checked on the Mac (lncrnadisease_benchmark_leaf
  fold 1): the fixed-epoch final variant stays bit-identical; the early-stopping runs choose 44 (final) and 52
  (uniform negatives only) epochs.
- 2026-12-21: the original LDAGM's input build failed on the server for the four splits without archived inputs:
  its data_preprocessing notebook (run in ldagm_prep = aciids_dgl) imports obonet, and its GCN-AE notebook (run in
  aciids_project) imports matplotlib; neither environment had them (on the Mac they ran in anaconda base, which has
  both). `create_server_environments.sh` adds obonet 1.1.1 to aciids_dgl and matplotlib 3.11.2 to aciids_project (the
  Mac's versions); `check_server_environments.sh` imports them.
- 2026-12-21: faster ablation runs, no result changed. `method_registry.Method` gains `runs_per_fold` (False for hgcgan,
  whose driver runs the five folds in one call, and ldascgb, which rebuilds the split's inputs at every call) and
  `relative_cost`; new `N_FOLDS`, `SPLITS_BY_DECREASING_COST`. `run_ablation.py`: one job per (method, split, fold)
  (`build_jobs`, `compute_job_order_key`: the jobs that wait last, then the costliest first), `run_method_on_split`
  -> `run_method_job(method, split, fold_number)`, per-fold logs `<method>_<split>_seed<k>_fold<k>.log`, the variant's
  wait per fold; split setup commands under a per-path lock (`run_command` -> `execute_command`,
  `_split_setup_locks_by_path`); the splits prepared in parallel. `run_old_repo_glalda.build_glalda_inputs_if_missing`
  builds under a file lock (`build_<split>_<protocol>.lock`), so parallel folds build the split's inputs once.
- 2026-12-22, at the user's request: size ablation of our model on the six leaf splits, clean 1:1 test negatives. New
  variants `<final variant with early stopping>_hidden_dim_<size>` (`Variant.ldagm_hidden_dim`: LDAGM's width, the
  size both branches are projected to and summed into; final model 50) and `..._node_embedding_dim_<size>`
  (`Variant.node_embedding_dim`: the masked VGAE's output size; final model 128), sizes 32, 64, 128, 256, 512, the final
  model's own size left out (README count 78 -> 87). `method_registry`: `FINAL_VARIANT_TAG`,
  `DIMENSION_ABLATION_SIZES`, `FINAL_MODEL_SIZE_BY_DIMENSION` ({"hidden_dim": 50, "node_embedding_dim": 128}),
  `build_dimension_ablation_method_name` (`cross_fitted_ldagm_<dimension>_<size>`, or `cross_fitted_ldagm` for the
  final model's size), `DIMENSION_ABLATION_METHOD_NAMES`, `_build_dimension_ablation_method` (a width variant runs
  after `cross_fitted_ldagm` and reads its cached node embeddings), all in `OUR_MODEL_VARIANT_TAG_BY_METHOD` and
  `METHODS` but not in `DEFAULT_METHOD_ORDER`. New `run_dimension_ablation.py` (run_ablation.py on
  `ratio_1_heuristic_top_10_without_training_negatives_without_repeated_negatives` with the final model and the chosen
  sizes; `choose_method_names`, `check_dimension_ablation_variants`: each variant differs from the final one by its
  size alone) and `summarize_dimension_ablation.py` (`dimension_ablation_summary.{csv,md}` in the scheme's folder;
  `build_dimension_sizes`, `load_embedding_devices`, `build_summary_rows`, `format_size_table`,
  `format_dimension_section`).
- 2026-12-23, at the user's request: pair-level predictions of every scheme without the fold inputs (a scheme folder
  is about 1 GB of graph matrices). New `negative_ratio_ablation/export_pair_predictions.py` (project environment):
  `cache/pair_predictions/<scheme>_pair_predictions.csv.gz` (columns `scheme`, `split`, `seed`, `fold`, `test_set`,
  `paper_label`, `lncrna_index`, `disease_index`, `lncrna_name`, `disease_name`, `label`, `<method>_score`) and
  `<scheme>_saved_folds.csv` (`split`, `method`, `seed`, `n_folds`, `folds`); constants `DEFAULT_OUTPUT_DIR`,
  `FOLD_INPUT_FILE_PATTERN`; functions `list_scheme_names`, `list_method_names`, `list_fold_inputs`,
  `load_entity_names`, `load_saved_fold_paths`, `build_scheme_pair_predictions`, `run_export_pair_predictions`.
- 2026-12-23, at the user's request: leaf splits of the five direct-annotation datasets with true-path completed
  labels, a sensitivity variant. New `negative_ratio_ablation/build_completed_leaf_splits.py` (`load_disease_doids`,
  `link_split_into_old_repo`, `build_completed_leaf_split`, `run_build_completed_leaf_splits`; constants
  `OLD_REPO_SPLIT_LINK_DIR`, `COMPLETED_SPLIT_LABEL`, `DIRECT_ANNOTATION_SPLIT_LABEL`) writes
  `<dataset>_completed_leaf` next to `<dataset>_leaf`; its split_report.json gains `completed_from`, `labels`,
  `recorded_labels`. `scheme_layout`: `DIRECT_ANNOTATION_LEAF_SPLIT_NAMES`, `build_completed_leaf_split_name`,
  `COMPLETED_LEAF_SPLIT_NAMES`, `ALL_SPLIT_NAMES`, `choose_split_names` (`--splits completed`); run_ablation.py uses
  `choose_split_names`; summarize_ablation.py and summarize_dimension_ablation.py list `ALL_SPLIT_NAMES`;
  `method_registry.SPLITS_BY_DECREASING_COST` gains the five splits; `published_baselines/run_hgcmlda.CODE_FOLDER_BY_SPLIT`
  gains `hgcmlda_dataset2_completed_leaf` (the authors' Dataset2 code, as `hgcmlda_dataset2_leaf`).
- 2026-12-23, at the user's request: component ablation of our model at sizes 64/64, and a case study. No reported
  result changes: the defaults keep every code path (checked: `build_fold_inputs` of four variants bit-identical before
  and after, on cached embeddings) and every node-embedding cache name.
  - `config`: `Variant` gains `use_input_derived_version_weights` (False: equal scenario weights),
    `mask_edge_rate` and `mask_row_rate` (default `MASK_EDGE_RATE`, `MASK_ROW_RATE`); feature sets
    `three_path_and_semantic_scores` ([4, 10]) and `kronrls_gip_and_semantic_scores` ([1, 10]); `REFERENCE_VARIANT_TAG`
    (`three_features_with_embeddings_test_reads_chunk_graph_mean_with_early_stopping_hidden_dim_64_node_embedding_dim_64`,
    the final model with early stopping at LDAGM width 64 and masked VGAE output size 64);
    `COMPONENT_ABLATION_CHANGES_BY_SUFFIX` and `_COMPONENT_ABLATION_DESCRIPTION_BY_SUFFIX`: 27 variants
    `<REFERENCE_VARIANT_TAG>_<suffix>` (README count 87 -> 115).
  - `masked_vgae.train_masked_vgae`: parameters `mask_edge_rate`, `mask_row_rate` (were the constants).
    `cross_fitted_embeddings`: the same parameters through `compute_graph_node_embeddings`,
    `load_or_compute_graph_node_embeddings` (other rates enter the hash and the cache name:
    `<model>[_embedding_dim<d>][_mask_edge_rate<r>][_mask_row_rate<r>][_cuda]_seed<k>_<run label>_<hash>.npy`) and
    `compute_cross_fitted_node_embeddings`; parameter `cache_run_label` (the run label in place of `fold<k>`).
  - `chunk_cross_fitting`: `compute_equal_version_weights`; `build_cross_fitting_plan` parameter
    `use_input_derived_version_weights`.
  - `run_cross_validation`: `build_fold_inputs` split into `build_fold_inputs` (the fold's pairs and graph, the
    degree-matched negative mask) and `build_graph_inputs` (plan, embeddings, scores of a given `training_graph`;
    parameters `classifier_train_pair_mask`, `cache_run_label`); `compute_fold_node_embeddings` parameter
    `cache_run_label`.
  - `dataset_files`: `build_full_graph`, `_build_heterogeneous_graph` (shared with `build_graph_without_test_links`),
    `load_lncrna_names`, `load_positive_pairs`. `seeds`: `compute_case_study_negative_seed`,
    `_CASE_STUDY_NEGATIVE_SEED_STREAM` (2030).
  - `negative_ratio_ablation/method_registry`: `REFERENCE_METHOD_NAME`
    (`cross_fitted_ldagm_hidden_dim_64_node_embedding_dim_64`), `REFERENCE_VARIANT_TAG`,
    `COMPONENT_ABLATION_SUFFIXES_BY_GROUP` (groups `cross_fitting`, `chunking_scenarios`, `pair_features`,
    `number_of_chunks`, `mask_edge_rate`, `mask_row_rate`), `COMPONENT_ABLATION_GROUPS_WITH_OWN_EMBEDDINGS`,
    `build_component_ablation_method_name` (`<REFERENCE_METHOD_NAME>_<suffix>`), `COMPONENT_ABLATION_METHOD_NAMES`,
    `_build_component_ablation_method` (runs after the reference model's job on the same fold).
  - New `negative_ratio_ablation/run_component_ablation.py` (`SCHEME_NAME`, `MAX_FILE_NAME_LENGTH`,
    `choose_method_names`, `check_component_ablation_variants`, `check_file_name_lengths`, `run_component_ablation`)
    and `summarize_component_ablation.py` (`component_ablation_summary.{csv,md}`,
    `component_ablation_paired_differences.csv` with columns `group`, `variant`, `metric`, `splits`, `n_folds`,
    `mean_difference`, `n_better`, `wilcoxon_significance_probability`; `REFERENCE_LABEL`, `PAIRED_METRIC_KEYS`,
    `DESCRIPTION_BY_GROUP`, `build_variant_method_name`, `load_fold_records`, `load_validation_aucs`,
    `build_summary_rows`, `find_complete_splits`, `compute_paired_differences`, `summarize_paired_differences`,
    `build_paired_difference_rows`, `format_number`, `format_group_section`, `summarize_component_ablation`).
  - New `run_case_study.py` (`CASE_STUDY_FOLD_INDEX`, `CASE_STUDY_CACHE_RUN_LABEL` ("full_graph"),
    `DEFAULT_SPLIT_NAME`, `DEFAULT_DISEASE_DOIDS`, `DEFAULT_SEEDS`, `DEFAULT_TOP_COUNT`, `build_candidate_set_name`
    (`candidates_doid_<number>`), `build_case_study_dir`, `build_training_pairs`, `_save_npz_atomically`,
    `run_case_study_seed`, `load_seed_results`, `build_candidate_ranking`, `summarize_case_study`, `run_case_study`).
    Outputs in `cache/case_study/<variant>/`: `<split>_seed<k>.npz`, `<split>_<doid>_candidate_ranking.csv` (columns
    `rank`, `novel_rank`, `lncrna_name`, `lncrna_index`, `mean_probability`, `probability_sd`, `mean_seed_rank`,
    `is_implied_by_ontology`, `is_below_known_disease`, `n_known_diseases`, `probability_seed<k>`),
    `<split>_summary.md`.
- 2026-12-23, correction at the user's request: the reference model of the component ablation and the case study is
  LDAGM width 64 with the masked VGAE output size kept at 128 (not 64/64). `config.REFERENCE_VARIANT_TAG` is now the
  size ablation's variant
  `five_features_with_embeddings_test_reads_chunk_graph_mean_without_mirna_scores_with_early_stopping_hidden_dim_64`.
  The 64/64 variant `three_features_with_embeddings_test_reads_chunk_graph_mean_with_early_stopping_hidden_dim_64_node_embedding_dim_64`
  is removed (README count 115 -> 114). `method_registry.REFERENCE_METHOD_NAME` is
  `build_dimension_ablation_method_name("hidden_dim", 64)` (`cross_fitted_ldagm_hidden_dim_64`, its saved scores
  reused). The component methods are renamed
  `cross_fitted_ldagm_hidden_dim_64_node_embedding_dim_64_<suffix>` -> `cross_fitted_ldagm_hidden_dim_64_<suffix>`, and
  the variants `<64/64 tag>_<suffix>` -> `<REFERENCE_VARIANT_TAG>_<suffix>`. `run_ablation.compute_job_order_key` now
  orders by `compute_dependency_depths` (new: the depth of a method in the `runs_after` chain within the run), not by
  `bool(runs_after)`. Otherwise a run whose depth-0 method itself has a `runs_after` outside the run could fill every
  worker with jobs waiting for it (the order of the existing runs is unchanged).
- 2026-12-24, at the user's request: a component-ablation group of the masked VGAE's encoder. No reported result
  changes: the default encoder (`"mlp"`) keeps the model, its initial weights and every node-embedding cache name
  (checked: the reference VGAE's embeddings and cache name on the `dataset1_v2026_leaf` fold-1 graph, CPU, identical
  before and after).
  - `config`: `VGAE_ENCODER` (`"mlp"`), `VGAE_ENCODERS` (`"mlp"`, `"gcn"`, `"relational_gcn"`, each with a
    description); `Variant.vgae_encoder`; `COMPONENT_ABLATION_CHANGES_BY_SUFFIX` gains `with_gcn_encoder` and
    `with_relational_gcn_encoder` (README count 114 -> 116).
  - `masked_vgae`: `ASSOCIATION_RELATION_ENTITY_PAIRS`, `VGAE_RELATION_NAMES` (`similarity`, `lncrna_disease`,
    `lncrna_mirna`, `mirna_disease`), `_draw_latent_sample` (the reparameterisation, was inline in
    `MaskedVGAE.forward`), `compute_gcn_normalized_adjacency`, `MaskedGCNVGAE` (layers `hidden_layer`, `mu_layer`,
    `log_var_layer`, as `MaskedVGAE`), `build_relation_block_masks`, `compute_mean_normalized_relation_adjacencies`,
    `MaskedRelationalGCNVGAE` (layers `hidden_self_layer`, `hidden_relation_layers`, `mu_self_layer`,
    `mu_relation_layers`, `log_var_self_layer`, `log_var_relation_layers`; non-persistent buffer
    `relation_block_masks`), `build_masked_vgae`; `train_masked_vgae` parameter `vgae_encoder`.
  - `cross_fitted_embeddings`: parameter `vgae_encoder` of `compute_graph_node_embeddings`,
    `load_or_compute_graph_node_embeddings` (another encoder enters the hash and the cache name:
    `<model>[_embedding_dim<d>][_mask_edge_rate<r>][_mask_row_rate<r>][_<encoder>_encoder][_cuda]_seed<k>_<run label>_<hash>.npy`)
    and `compute_cross_fitted_node_embeddings`; `run_cross_validation.compute_fold_node_embeddings` passes
    `variant.vgae_encoder`.
  - `negative_ratio_ablation/method_registry`: group `vgae_encoder` in `COMPONENT_ABLATION_SUFFIXES_BY_GROUP` and
    `COMPONENT_ABLATION_GROUPS_WITH_OWN_EMBEDDINGS` (methods `cross_fitted_ldagm_hidden_dim_64_with_gcn_encoder`,
    `cross_fitted_ldagm_hidden_dim_64_with_relational_gcn_encoder`); `summarize_component_ablation.DESCRIPTION_BY_GROUP`
    gains `vgae_encoder`.
- 2026-12-29, at the user's request: updated versions of the four MeSH-named published datasets (new lncRNA-disease
  links from the newer release of the database each was built from, restricted to its own lncRNAs and diseases, as
  the v2026 update of Fu and Zhou). The published folders and every reported result are unchanged.
  - `published_baselines/paper_datasets`: `_load_mesh_descriptor_terms` -> `load_mesh_descriptor_terms` (now used by
    another module; same function).
  - New `published_baselines/build_updated_paper_datasets.py`: `UPDATED_DATASET_SUFFIX` (`_v2026`),
    `LNCRNADISEASE_PATH`, `LNC2CANCER_PATH`, `RNADISEASE_PATH`, `PREDICTION_TOOL_NAMES`, `SOURCE_NAMES_BY_DATASET`,
    `N_REPORTED_UNMAPPED_DISEASE_NAMES`, `BULK_PUBLICATION_LNCRNA_COUNT`, `MAX_PUBLICATION_LNCRNAS` (default 20,
    the user's choice: records of profiling publications left out; `--keep-every-record` keeps them),
    `N_REPORTED_PUBLICATIONS`,
    `load_curated_doid_by_disease_name`, `map_disease_names_to_curated_doids`, `load_lncrnadisease_records`,
    `load_lnc2cancer_records`, `load_rnadisease_records`, `count_publication_lncrnas`, `RECORD_LOADER_BY_SOURCE`,
    `PublishedDatasetFolder`, `load_published_dataset_folder`, `LinkUpdate`, `resolve_record_descriptor_ids`,
    `build_dataset_disease_lookups`, `build_link_update`, `build_update_report`, `write_lncrna_disease_csv`,
    `write_updated_dataset`, `run_updated_paper_datasets`. Outputs `data/paper_datasets/<dataset>_v2026/` and
    `<dataset>_v2026_leaf/`, with `provenance/lnc_di_edges.csv` (columns `lncrna_name`, `disease_name`, `in_old`,
    `in_new`, `sources`, `matching_rules`, `n_pubmed_ids`, `is_bulk_only`).
  - CLAUDE.md: `rnadisease` and `lnc2cancer` added to the database names allowed in identifiers.
- 2026-12-29, at the user's request: the runs on the four updated datasets, and a masked GAE. No reported result
  changes: the masked VGAE path, its random stream and every cache name are unchanged (checked: the reference VGAE's
  embeddings and cache name on the dataset1_v2026_leaf fold-1 graph, CPU, identical before and after).
  - `masked_vgae`: `_draw_latent_sample` parameter `is_variational` (False: z = mu, the noise still drawn);
    `MaskedVGAE.is_variational`, `MaskedRelationalGCNVGAE.is_variational`; `build_masked_vgae` and
    `train_masked_vgae` parameter `is_variational` (False: no KL term).
  - `config`: node-embedding model `masked_gae` in `NODE_EMBEDDING_MODELS`; `COMPONENT_ABLATION_CHANGES_BY_SUFFIX`
    gains `without_degree_matched_training_negatives` and `masked_gae_with_four_chunks` (README count 116 -> 118).
  - `cross_fitted_embeddings`: `masked_gae` trained by `masked_vgae.train_masked_vgae(is_variational=False)`, seeded as
    the VGAEs, cached as `masked_gae_[cuda_]seed<k>_<run label>_<hash>.npy`.
  - `negative_ratio_ablation/method_registry`: groups `training_negatives` and `node_embedding_objective` (the latter in
    `COMPONENT_ABLATION_GROUPS_WITH_OWN_EMBEDDINGS`); `SPLITS_BY_DECREASING_COST` gains the four `*_v2026_leaf` splits.
    `summarize_component_ablation.DESCRIPTION_BY_GROUP` gains both groups. `summarize_ablation.format_metric_table`
    also lists the saved methods outside `DEFAULT_METHOD_ORDER` (after them, sorted).
  - `negative_ratio_ablation/scheme_layout`: `UPDATED_LEAF_SPLIT_NAMES`, `V2026_LEAF_SPLIT_NAMES`, both in
    `ALL_SPLIT_NAMES`; `choose_split_names` keywords `updated` and `v2026`.
  - `published_baselines/run_hgcmlda.CODE_FOLDER_BY_SPLIT` gains `hgcmlda_dataset2_v2026_leaf` (Dataset2 code).
  - New `negative_ratio_ablation/run_updated_dataset_experiments.py`: `BASELINE_METHOD_NAMES`,
    `UPDATED_SPLIT_VARIANT_SUFFIXES`, `NEW_VARIANT_SUFFIXES`, `OUR_V2026_SPLIT_NAMES`, `FU_SPLIT_NAME`,
    `HIGHER_RATIO_MAX_SHORTFALL_RATE` (0.03 at 1:2 to 1:5, the user's choice; 1:1 keeps 0.02), `CLEAN_SCHEME_OPTIONS`,
    `build_variant_method_names`, `build_stages`, `build_clean_scheme_name`, `link_updated_splits_into_old_repo`,
    `run_stage`, `run_updated_dataset_experiments`.
  - Later the same day, after the server run skipped MNDR v2026 at 1:1 (worst fold 6.77% short of its D and H
    negatives, over the 2% limit): `run_updated_dataset_experiments.MNDR_SPLIT_NAME` and
    `MNDR_RATIO_1_MAX_SHORTFALL_RATE` (0.07); `build_stages` gives MNDR v2026 its own 1:1 stage `mndr_ratio_1`, so no
    other split's test negatives are rebuilt.
  - Later the same day, after four of the five GLALDA folds of hgcmlda_dataset1_v2026_leaf failed on the server (the
    folds' processes copied the authors' code for the new split at the same moment): `old_repo_baselines.
    hold_code_preparation_lock` and `CODE_PREPARATION_LOCK_FILE_NAME` (`cache/baseline_code_preparation.lock` of the
    old repo copy); `run_old_repo_glalda.build_glalda_inputs_if_missing` also writes the split's code copy, under the
    lock; `run_old_repo_mmhgan.prepare_mmhgan_code` takes the lock around the new `_write_mmhgan_code` (its former
    body). No result changes.
  - New `negative_ratio_ablation/estimate_remaining_run_time.py` (reads a run's log, changes nothing): `StageLog`,
    `DurationEstimator`, `load_stage_logs`, `load_split_pair_count`, `compute_job_fold_count`, `compute_job_cost`,
    `compute_stage_end_time`, `is_job_saved`, `is_split_expected_skipped`, `find_prerequisite_job`,
    `build_later_stage_logs`, `build_split_setup_command_texts`, `load_job_seconds_without_split_setup`, `run_estimate`;
    constants `COMMAND_LINE_PATTERN`, `COMMAND_EXIT_PATTERN`, `SAVED_JOB_SECONDS`, `SHORTEST_TRAINED_JOB_SECONDS`,
    `DEFAULT_SECONDS_PER_COST_UNIT`, `RUNNING_OVERRUN_RATE`, `MODEL_FIT_ITERATIONS`, `SPLIT_SIZE_EXPONENT`,
    `EXPECTED_SKIPPED_SPLITS_BY_RATIO`.
- 2026-12-29, at the user's request: the final model is the masked GAE with 4 chunks per chunking scenario (in place of
  the masked VGAE with 5), and the main comparison, the component ablation (now with the size ablation), and the case
  study are run again with it. The masked VGAE model's runs are kept and stay reproducible: its variants are
  unchanged, except the component ablation of the masked VGAE reference, no longer registered (its variants
  `<masked VGAE reference tag>_<suffix>` and methods `cross_fitted_ldagm_hidden_dim_64_<suffix>` are at commit
  af9730a). No reported result of the masked VGAE model changes.
  - `config`: the old `REFERENCE_VARIANT_TAG` value is now `MASKED_VGAE_REFERENCE_VARIANT_TAG`; `REFERENCE_VARIANT_TAG`
    = `three_scores_with_masked_gae_embeddings` (the masked VGAE reference with `node_embedding_model="masked_gae"`
    and `n_cross_fit_chunks=REFERENCE_N_CROSS_FIT_CHUNKS` (4): checked equal, but for the description, to the old
    variant `<masked VGAE reference tag>_masked_gae_with_four_chunks`). New `MASKED_AUTOENCODER_MODELS` (the models
    that read the mask rates, the encoder and another output size: masked VGAE and masked GAE), `COMPONENT_ABLATION_SIZES`,
    `COMPONENT_ABLATION_LDAGM_HIDDEN_DIMS`, `COMPONENT_ABLATION_NODE_EMBEDDING_DIMS`,
    `COMPONENT_ABLATION_N_CROSS_FIT_CHUNKS`, `_WORD_BY_CHUNK_COUNT`. `COMPONENT_ABLATION_CHANGES_BY_SUFFIX` is the
    final model's: `four_chunks` -> `three_chunks` and `five_chunks` (with `two_chunks`), `masked_gae_with_four_chunks`
    -> `with_kl_term` (the masked VGAE), new `hidden_dim_<size>` and `node_embedding_dim_<size>`;
    `without_cross_fitting` also sets `n_cross_fit_chunks` back to `N_CROSS_FIT_CHUNKS` (unused without chunks).
    Variants: 118 -> 128 (the 31 of the old component ablation out; the final model and its 40 in).
  - `negative_ratio_ablation/method_registry`: the old `REFERENCE_METHOD_NAME` value (`cross_fitted_ldagm_hidden_dim_64`)
    is now `MASKED_VGAE_REFERENCE_METHOD_NAME`; `REFERENCE_METHOD_NAME` = `cross_fitted_ldagm_masked_gae` (a Method of
    its own, no `runs_after`); `REFERENCE_VARIANT_TAG` follows config. Component methods
    `cross_fitted_ldagm_masked_gae_<suffix>`; group `vgae_encoder` -> `embedding_encoder`; new groups `ldagm_width`
    and `node_embedding_size` (`REFERENCE_LDAGM_HIDDEN_DIMS`, `REFERENCE_NODE_EMBEDDING_DIMS`), the latter in
    `COMPONENT_ABLATION_GROUPS_WITH_OWN_EMBEDDINGS`. `DEFAULT_METHOD_ORDER` starts with the final model.
    `summarize_component_ablation.DESCRIPTION_BY_GROUP` follows.
  - `cross_fitted_embeddings`: the masked GAE takes another `embedding_dim`, mask rates and encoder, which enter its
    cache hash and name as the masked VGAE's; with the defaults the names and hashes are those of before (checked
    against the previous commit for both models, CPU and CUDA names).
  - `negative_ratio_ablation/run_updated_dataset_experiments`: stages rebuilt in three parts (`PART_NAMES`: main,
    ablation, case_study; arguments `--parts`, `--case-study-seeds`); `UPDATED_SPLIT_VARIANT_SUFFIXES`,
    `NEW_VARIANT_SUFFIXES`, `OUR_V2026_SPLIT_NAMES` and `build_variant_method_names` removed; new `ZHOU_SPLIT_NAME`,
    `build_component_ablation_method_names`, `run_case_study`; stages `zhou_ratio_<k>`, `component_ablation_ratio_1`,
    `component_ablation_mndr_ratio_1`.
  - `negative_ratio_ablation/run_component_ablation`: default `--splits v2026`; new `--max-shortfall-rate`.
  - CLAUDE.md: abbreviation `gae` added.
  - Later the same day, at the user's request, two ablations of the final model's masking (group `input_masking`):
    `without_row_masking` (`mask_row_rate` 0: `masked_vgae.train_masked_vgae` hides no row and draws none when the rate
    is 0; for a rate above 0 its masks and random stream are unchanged, checked against the previous commit) and
    `without_input_masking` (new node-embedding model `unmasked_gae`: the masked GAE trained without masks, cached as
    `unmasked_gae_[cuda_]seed<k>_...`). config's assert now allows a mask row rate of 0. Variants 128 -> 130.
    `run_experiments.EMBEDDING_MODEL_START_RANK` gains `masked_gae` and `unmasked_gae` (it had no `masked_gae`, so
    run_experiments.py stopped on a masked-GAE variant; the order changes no result).
- 2026-12-30: new `negative_ratio_ablation/compare_final_model_with_baselines.py` (reads the clean schemes' summaries,
  changes nothing): `load_metric_values`, `load_skipped_split_notes`, `compute_cell_rank`, `run_comparison`; constants
  `SPLIT_LABEL_BY_NAME` (the paper's dataset names of the six v2026 leaf splits), `COMPARED_METHOD_NAMES`,
  `METRIC_NAMES`, `HARD_TEST_SET_NAMES`, `SKIPPED_SPLIT_HEADER_PATTERN`.
- 2026-12-31: new `build_random_splits.py`, the random 5-fold split of the six v2026 datasets (`<dataset>_v2026_random`,
  next to each v2026 leaf split), at the user's request: the procedure of the old repo's `data_preprocessing.ipynb`
  (`folds()`: `random.seed(42)`, `random.shuffle`, `KFold(5)`) with the degree-matched negatives of
  `dataset_files.load_degree_matched_negative_pairs` and the heuristic ones of the old repo's
  `add_heuristic_negatives`. Functions `deal_random_folds`, `build_training_adjacency`,
  `draw_heuristic_negatives_by_fold`, `compute_random_split_report`, `build_disease_ancestor_matrix_of_split`,
  `check_against_old_random_split`, `run_random_split`; constants `N_RANDOM_SPLIT_FOLDS`, `HEURISTIC_SEED_OFFSET`,
  `RANDOM_SPLIT_SPLIT_LABEL`, `RANDOM_SPLIT_SOURCES`, `OLD_RANDOM_SPLIT_INDEX_DIRS`. On Fu and Zhou every index file
  equals the old random split's (`dataset2_v2026/index`, and the old repo's `our_dataset/dataset1_v2026/index`).
  - `negative_ratio_ablation/scheme_layout`: new `RANDOM_SPLIT_NAMES` (in `ALL_SPLIT_NAMES`), `--splits random`.
  - `negative_ratio_ablation/test_negative_schemes.build_split_test_negatives`: a split without `index/leaves.npy`
    (a random split) has no free pairs (`has_leaf_pairs`); the leaf splits are read as before (the clean 1:1 scheme
    of dataset2_v2026_leaf rebuilt equals the cached one).
- 2027-01-01: `negative_ratio_ablation/run_updated_dataset_experiments.py`: parts `random_split`, `leaf_split_seeds` and
  `cold_start`, run only when `--parts` names them (the default `--parts` is unchanged), at the user's request: our
  final model and the five baselines of the paper's main table at 1:1 on the six random splits (seed indices 0, 1, 2),
  on the six leaf splits (seed indices 1, 2) and on the six cold-start lncRNA splits (seed indices 0, 1, 2).
  Constants `PAPER_BASELINE_METHOD_NAMES`, `DEFAULT_PART_NAMES`, `DEFAULT_RANDOM_SPLIT_SEEDS`,
  `DEFAULT_LEAF_SPLIT_SEEDS`, `DEFAULT_COLD_START_SEEDS`, `MNDR_RANDOM_SPLIT_NAME`, `MNDR_COLD_START_SPLIT_NAME`,
  `RANDOM_SPLIT_INDEX_DIGEST_PATH`, `COLD_START_SPLIT_INDEX_DIGEST_PATH`, `BUILD_RANDOM_SPLITS_PATH`,
  `BUILD_COLD_START_SPLITS_PATH`; options `--random-split-seeds`, `--leaf-split-seeds`, `--cold-start-seeds`,
  `--skip-split-check`; functions `prepare_built_splits`, `_is_split_built`; `link_updated_splits_into_old_repo()` ->
  `link_splits_into_old_repo(split_names)`. `build_stages` takes `seeds`, `random_split_seeds`, `leaf_split_seeds` and
  `cold_start_seeds`, and each stage carries its seed text as a sixth element (`run_stage` passes it as `--seeds`; the
  stage header line ends with `, seeds <text>`). Stages `random_split_ratio_1`, `mndr_random_split_ratio_1`,
  `leaf_split_seeds_ratio_1`, `mndr_leaf_split_seeds_ratio_1`, `cold_start_ratio_1`, `mndr_cold_start_ratio_1`.
  - New `build_cold_start_splits.py`, the cold-start lncRNA split of the six v2026 datasets (`<dataset>_v2026_cs`,
    next to each v2026 leaf split): a port of the old repo's `build_eval_splits.build` for "cold-start lncRNA"
    (`groups_for`, `assign_folds`, `uniform_negatives`, `degree_negatives`, the group-aware validation, the heuristic
    negatives), reading the leaf split's files as `build_random_splits.py` does. Functions `group_positives_by_lncrna`,
    `deal_groups_into_folds`, `draw_uniform_negative_folds`, `draw_degree_matched_negative_indices`,
    `choose_validation_groups`, `find_cold_start_split_dirs_by_name`, `run_cold_start_split`, `parse_arguments`;
    constants `N_COLD_START_SPLIT_FOLDS`, `VALIDATION_POSITIVE_RATE`, `VALIDATION_SEED_OFFSET`, `COLD_START_SPLIT_LABEL`,
    `COLD_START_SPLIT_SOURCES`, `OLD_COLD_START_SPLIT_INDEX_DIRS`. On Fu and Zhou every index file equals the old
    repo's `our_dataset/dataset{1,2}_v2026_cs/index`; it replaces the `data/our_dataset/dataset{1,2}_v2026_cs` the old
    repo built (same index files). New file `negative_ratio_ablation/cold_start_split_index_digests.json`.
  - `build_random_splits.py`, shared with `build_cold_start_splits.py` (the random splits it builds are unchanged, byte
    for byte): `_find_dataset_dir` -> `find_dataset_dir`; `_remove_earlier_random_split(random_split_dir)` ->
    `_remove_earlier_split(split_dir, split_label)`; `_write_split_folder(leaf_split_dir, random_split_dir, ...)` ->
    `write_split_folder(leaf_split_dir, split_dir, leaf_split_inputs, split_label)`; `compute_random_split_report` ->
    `compute_split_report`; `check_against_old_random_split` -> `compare_with_old_index(old_index_dir, split_dir)` and
    `describe_old_index_check`; new dataclass `LeafSplitInputs` and `load_leaf_split_inputs`; options
    `--write-index-digests`, `--check-index-digests` (`parse_arguments`); functions `compute_index_content_digests`,
    `find_split_dir_from_source`, `find_random_split_dirs_by_name`, `write_index_digests(digest_path,
    split_dirs_by_name)`, `check_index_digests(digest_path, split_dirs_by_name)`; new file
    `negative_ratio_ablation/random_split_index_digests.json` (the build of 2026-12-31 on the Mac).
  - `negative_ratio_ablation/scheme_layout`: new `COLD_START_SPLIT_NAMES` (in `ALL_SPLIT_NAMES`), `--splits cold_start`.
    `find_dataset_dir` gives a random or cold-start split not built yet the folder of its leaf split (where the
    builders write it), so that a dry run on a machine without these splits prints their commands instead of failing
    with FileNotFoundError (the server's first dry run, 2027-01-01; a real run builds them before any stage).
  - The server's own build of the random splits (2027-01-01) differed from the Mac's in `index/negH_fold<k>.npy`
    (`np.argsort` of tied heuristic scores; numpy 2.4.6 on arm64 is not stable on ties): the docstrings, the README and
    the STOPPED message now say to copy the folders built on the Mac. No name and no result changes.
  - `negative_ratio_ablation/estimate_remaining_run_time.build_later_stage_logs`: the stages of the three new parts
    when the current stage is one of theirs.
  - `negative_ratio_ablation/method_registry.SPLITS_BY_DECREASING_COST`: the six random and six cold-start splits,
    each after its leaf split (job order only).
