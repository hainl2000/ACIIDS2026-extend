# CLAUDE.md

Guidance for Claude Code, and for anyone else, writing code in this repository.

## Project

Extended version of the ACIIDS 2026 code for lncRNA–disease association prediction (link prediction on a lncRNA / disease / miRNA heterogeneous graph). The improved code is moved here from `../ACIIDS2026/`. On the way, every identifier is renamed to follow the naming rules below. The old repo's `CLAUDE.md` describes the model, the datasets and the evaluation.

## Naming rules

These rules cover everything that has a name: variables, parameters, functions, methods, classes, constants, modules, dict keys, DataFrame columns, and cache, log and result file names.

### 1. Core rule

A name says what the value is. A reader who knows the paper but not the code should understand it without looking at where the value came from. If a variable needs a comment to explain what it holds, rename the variable and delete the comment.

Build a data name from the qualifiers down to the kind of data:

```
<subset>_<entities or label>_<method>_<kind>
test_degree_matched_negative_pairs      fit_labels      lncrna_gip_similarity      ldagm_logits_by_set
```

Leave out the parts that do not apply, but never leave out the kind.

### 2. Casing (PEP 8)

| What | Style | Example |
|---|---|---|
| variables, parameters, functions, methods | `snake_case` | `lncrna_disease_adjacency`, `build_training_graph()` |
| classes | `PascalCase` (acronyms stay capitals) | `MaskedVGAE`, `PairDataset` |
| module-level constants | `UPPER_SNAKE_CASE` | `VGAE_HIDDEN_DIM`, `CACHE_DIR` |
| modules and script files | `snake_case.py` | `stack_features.py` |
| private helpers | leading underscore | `_read_interaction_csv()` |

Biological names are lowercase inside identifiers: `lncrna_ids`, not `lncRNA_ids`. Keep the usual spelling (lncRNA, miRNA) in strings, docstrings, comments, log lines and plot labels.

### 3. Project vocabulary

Use these exact words. Do not invent synonyms.

**Entities**

| Concept | Write | Never |
|---|---|---|
| lncRNA | `lncrna` | `lnc`, `l`, `L` |
| disease | `disease` | `di`, `dis`, `d`, `D` |
| miRNA | `mirna` | `mi`, `m`, `M` |

**Entity pairs.** Name a block between two entity types `<row entity>_<column entity>`, in the matrix's row/column order: `lncrna_disease_*` (rows are lncRNAs, columns are diseases), `lncrna_mirna_*`, `mirna_disease_*`. A transposed block gets the swapped name: `disease_lncrna_adjacency = lncrna_disease_adjacency.T`.

**Kinds of data (suffix)**

| Suffix | Holds | Example |
|---|---|---|
| `_adjacency` | 0/1 association matrix between two entity types | `lncrna_disease_adjacency` (n_lncrnas, n_diseases) |
| `_similarity` | square similarity matrix of one entity type; name the method | `lncrna_pbpa_similarity`, `lncrna_gip_similarity`, `disease_semantic_similarity`, `mirna_functional_similarity`, `lncrna_fused_similarity` |
| `_kernel` | similarity used as a kernel (diagonal set to 1) | `disease_semantic_kernel` |
| `_graph` | dict or object holding the matrices of one graph | `training_graph` |
| `_pairs` | (n_pairs, 2) int array, one lncRNA–disease pair per row | `test_positive_pairs` |
| `_labels` | 0/1 vector aligned with a `_pairs` array | `validation_labels` |
| `_scores`, `_logits`, `_probabilities` | model output aligned with pairs | `ldagm_logits`, `stack_probabilities` |
| `_features` | (n_pairs, n_features) | `fit_pair_features` |
| `_feature_maps` | (n_lncrnas, n_diseases, n_features) | `stack_feature_maps` |
| `_embeddings` | (n_nodes, dim) node vectors | `node_embeddings` |
| `_degrees` | number of links per node | `lncrna_degrees`, `log_disease_degrees` |
| `_mask` | boolean array | `validation_positive_mask`, `association_block_mask` |
| `_path`, `_dir` | file path, directory path | `summary_csv_path`, `cache_dir` |

**Subsets and labels**

| Word | Means |
|---|---|
| `train` | all training pairs of a fold, before the validation hold-out |
| `fit` | training pairs minus the validation pairs; what a model is fitted on |
| `validation` | held-out training pairs; every model choice is made on them |
| `test` | the fold's test pairs; never used for a choice |
| `positive`, `negative` | the label of a pair |

**Negative types.** In code: `uniform`, `degree_matched`, `heuristic`, `mixed`. The paper labels U, D, H and MIX appear only in printed tables, plots and the paper, through one mapping such as `PAPER_LABEL = {"test_uniform": "U", ...}`. Evaluation-set keys: `"fit"`, `"validation"`, `"test_uniform"`, `"test_degree_matched"`, `"test_heuristic"`, `"test_mixed"`.

**Graph states**

| Name | Holds |
|---|---|
| `full_graph` | every known link of the dataset |
| `training_graph` | the fold's graph with its test and validation positives removed |
| `<base>_without_<what was removed>` | a copy with something removed: `adjacency_without_chunk`, `graph_without_test_links` |
| `masked_<base>` | a copy with entries hidden at random for one training step: `masked_input_adjacency` |

Never call a changed copy `new_*`, `cut_*`, `modified_*` or `*_2`. Say what changed.

**Counts, indices and node ids**

- Counts: `n_<plural noun>`: `n_lncrnas`, `n_diseases`, `n_mirnas`, `n_folds`, `n_seeds`.
- `_index` (one int) and `_indices` (array) are 0-based positions. `_number` is 1-based and is used only in file names, logs and tables: `fold_index` in code, `fold_number = fold_index + 1` in `..._fold1.npz`.
- The index files (`index/positive_ij.npy`, ...) store each pair as two **node ids** of the heterogeneous graph: a lncRNA's node id is its index, and a disease's node id is `n_lncrnas + disease index`. A `*_pairs` array always holds node ids, like the files. When you remove the offset, the result is an index and is named as one: `disease_indices = test_pairs[:, 1] - n_lncrnas`. Never put node ids in a `*_index` variable, or indices in a `*_node_id` variable.

**Seeds and randomness.** `BASE_SEED` (config), `seed_index` (0 … n_seeds − 1), one named seed per component (`vgae_seed`, `ldagm_seed`, `gbm_seed`), and generators named for their use (`cross_fit_rng`).

### 4. Functions, classes, constants, files

- **Functions start with a verb**, and the name says what they return:
  - `load_*` reads from disk.
  - `build_*` assembles a structure.
  - `compute_*` returns a numeric result.
  - `train_*` returns a fitted model.
  - `predict_*` returns scores.
  - `choose_*` returns a selected setting.
  - `run_*` runs a whole procedure and writes its results.

  Examples: `load_interaction_matrices()`, `build_training_graph()`, `compute_gip_similarity()`, `train_masked_vgae()`, `predict_ldagm_logits()`. If a function returns a tuple, its docstring names every element.
- **Booleans** start with `is_`, `has_` or `use_`: `is_cold_start_split`, `has_heuristic_negatives`, `use_aggregate`.
- **Classes** are nouns: `MaskedVGAE`, `PairDataset`, `StackFeatureBuilder`.
- **Constants** state their role, with a unit-like suffix where it helps: `_RATE` for a fraction in [0, 1], `_DIM` for a size, `_EPOCHS`, `_PATIENCE`, `_PARAMS` for a dict of settings (`GBM_PARAMS`, not `GBM`), `_GRID_SIZE` for a number of grid points (`BLEND_GRID_SIZE`, not `BLEND_GRID`).
- **Modules** are named for what is inside: `similarities.py`, `stack_features.py`, `masked_vgae.py`. Scripts that do something start with a verb: `run_cross_validation.py`, `build_eval_splits.py`, `plot_pipeline.py`. No catch-all or versioned names: `utils.py`, `helpers.py`, `misc.py`, `common.py`, `new_model.py`, `test2.py`, `final_v3.py`.
- **Cache and result files**: `<model>_<variant>_<split>_seed<k>_fold<k>.<ext>`, written in words: `ldagm_dataset1_v2026_leaf_seed0_fold1.npz`, not `..._s0_f1.npz`.
- **Experiment variant tags** are snake_case words that say what the variant changes, such as `without_kl_term` or `fused_similarity_only`. Codes like `hf-nola`, `rsn-v1` or `sel5-nomu` are not allowed. List every tag once in `config.py`, with a one-line description.

### 5. Forbidden names

1. **One- and two-letter names**, except those allowed in section 6: `x`, `Y`, `A`, `G`, `L`, `S`, `w`, `s`, `t`, `m`, `dl`, `dd`, `pf`, `nf`, `pm`, `nm`, `el`, `ed`, `cp`, `ds`.
2. **Formula codes and letter–digit names**: `P3`, `RA3`, `M2`, `Yc`, `MIL`, `LJ`, `SEM`, `Lg`, `Xt`.
3. **Generic words used alone**: `data`, `tmp`, `temp`, `res`, `result`, `out`, `ret`, `obj`, `info`, `item`, `ctx`, `rec`, `pre`, `sets`, `arr`, `lst`, `df`, `value`. They are fine after a specific word: `fold_result`, `split_summary`.
4. **Numbered or versioned copies**: `pos2`, `fit_pos2`, `x1`, `model_new`, `scores_final2`. Name the difference instead.
5. **Type prefixes**: `list_lncrna_id`, `arr_scores`, `dict_folds`. Use a plural noun (`lncrna_ids`) or `<values>_by_<key>` (`scores_by_fold`). Add a type suffix only when two forms of the same data share one scope: `scores` and `scores_tensor`.
6. **Non-English, misspelled or invented words**: `cutted_graph`, `lay_disease`. Use plain English that says what happened: `graph_without_test_links`.
7. **Names that shadow built-ins or our modules**: `id`, `list`, `sum`, `max`, `min`, `input`, `type`, `iter`, `data`, `config`, `stack`.
8. **One name for two things.** In the old repo, `A` was the heterogeneous adjacency in `ldagm_branch.py` but the Disease-Ontology ancestor matrix in `stack.py`. `G` was the Disease-Ontology graph or a matrix of eigenvalue products. `dl` was a raw degree in one function and a log degree in another. In this repo a name means one thing everywhere.
9. **Lambdas bound to a name**: `read = lambda f: ...`, `get = lambda Fm, pr: ...`, `inv = lambda v: ...`. Write a `def` with a descriptive name, such as `safe_reciprocal()` or `values_at_pairs()`.

### 6. Allowed short names and abbreviations (closed lists)

**Short names**

| Name | Allowed when |
|---|---|
| `i`, `j`, `k` | an integer counter in a loop of at most 3 lines that only indexes |
| `_` | an ignored value |
| `np`, `pd`, `nx`, `plt`, `torch`, `nn`, `F` | standard import aliases (`F` = `torch.nn.functional`) |
| `rng` | the only `np.random.Generator` in the function |
| `mu`, `log_var`, `z` | inside the VGAE model and its loss, where they are the VAE formula's names. Outside the model, `mu` is `node_embeddings` |
| `model`, `optimizer`, `loss`, `logits`, `loader` | when there is only one of each in the function |

**Abbreviations.** Only these may appear inside names: `n_` (count prefix), `id`/`ids`, `dim`, `max`, `min`, `std`, `log`, `auc`, `aupr`, `gip`, `pbpa`, `kronrls`, `vgae`, `gae` (graph autoencoder; `masked_gae`), `graphmae`, `dgl`, `ldagm`, `gbm`, `lightgbm`, `xgboost`, `mlp`, `rwr`, `cf` (collaborative filtering), `kl`, `cv`, `doid`, `csv`, `npz`, `dir`, `cpu`, `gpu`, `cuda`; for the published baselines (`published_baselines/`): their method names `hgcmlda`, `vghb` (LDA-VGHB), `garb` (LDA-GARB), `gchirflda`, `mvigcn`, `hgcgan` (HGC-GAN), `mmhgan`, `ldascgb` (LDA-SCGB), `glalda`, the databases `mesh`, `mndr`, `lncrnadisease`, `rnadisease` (RNADisease), `lnc2cancer` (Lnc2Cancer), and `svd`, `nmf`, `gcn`, `gat`, `knn`, `gmm`, `mxnet`, `rmsprop`.

Spell out everything else:

| Write | Not |
|---|---|
| `validation` | `val` |
| `positive`, `negative` | `pos`, `neg` |
| `index`, `indices` | `idx`, `ij` |
| `similarity` | `sim` |
| `semantic` | `sem` |
| `functional` | `func` |
| `degree` | `deg` |
| `embedding` | `emb` |
| `probability` | `prob`, `p` |
| `feature` | `feat` |
| `learning_rate` | `lr` |
| `disease_ontology` | `do` |
| `resource_allocation` | `ra` |

To use a new abbreviation, first add it to this list.

### 7. Length and scope

- Aim for 2–4 words. The wider the scope, the fuller the name. A loop variable can be one word (`fold_index`, `pair`), but not a letter outside section 6.
- A name that needs more than about 5 words usually stands for a group of values. Use a dict (`<values>_by_<key>`) or a small dataclass with named fields instead.
- Use a plural for a collection (`lncrna_ids`, `test_pairs`) and a singular for one item (`lncrna_id`).
- Name dicts `<values>_by_<key>`: `ldagm_logits_by_set`, `auc_by_fold`, `pairs_by_set`.
- When the name does not give an array's shape, put the shape in the docstring: `lncrna_disease_adjacency: (n_lncrnas, n_diseases), 0/1`.

### 8. Renames from the old repo

| Old (`../ACIIDS2026`) | New |
|---|---|
| `Y` | `lncrna_disease_adjacency` (binary, from the training graph) |
| `LM`, `MD` | `lncrna_mirna_adjacency`, `mirna_disease_adjacency` |
| `SEM` | `disease_semantic_similarity` |
| `LJ` | `lncrna_mirna_jaccard_similarity` |
| `GL`, `GD` | `lncrna_gip_similarity`, `disease_gip_similarity` |
| `dl`, `dd` | `lncrna_degrees`, `disease_degrees` (after `log1p`: `log_lncrna_degrees`, `log_disease_degrees`) |
| `P3`, `RA3` | `three_path_counts`, `three_path_resource_allocation` |
| `M2`, `RA2` | `mirna_path_counts`, `mirna_path_resource_allocation` |
| `MIL` | `shared_mirna_lncrna_profile` |
| `maxsem`, `meansem` | `max_semantic_similarity`, `mean_semantic_similarity` |
| `cf_l`, `cf_d` | `gip_cf_lncrna_scores`, `gip_cf_disease_scores` |
| `x` = `data.fold_inputs(...)` | `training_graph` = `build_training_graph(...)` |
| `Yc` | `adjacency_without_chunk` |
| `A` (heterogeneous graph), `A` (ancestors) | `heterogeneous_adjacency`, `disease_ancestor_matrix` |
| `G` (Disease Ontology), `G` (KronRLS) | `disease_ontology_graph`, `eigenvalue_products` |
| `el`, `ed`; `lam, U`; `gam, V` | `lncrna_eigendecomposition`, `disease_eigendecomposition`; `lncrna_eigenvalues, lncrna_eigenvectors`; `disease_eigenvalues, disease_eigenvectors` |
| `sig` | `kronrls_sigmas` |
| `L, D, M` (sizes) | `n_lncrnas`, `n_diseases`, `n_mirnas` |
| `pos`, `neg` | `positive_pairs`, `negative_pairs` |
| `pf`, `nf` | `positive_fold_indices`, `negative_fold_indices` |
| `tr_pos`, `te_negU` | `train_positive_pairs`, `test_uniform_negative_pairs` |
| `negD_all` | `degree_matched_negative_pairs` |
| `pm`, `nm` | `validation_positive_mask`, `validation_negative_mask` |
| `sets` | `pairs_by_set` |
| `L`, `S` (scores), `Lg` | `ldagm_logits_by_set`, `stack_logits_by_set` |
| `w` | `ldagm_blend_weight` |
| `zfit()`; `za`, `zb` | `fit_zscore_standardizer()`; `standardize_ldagm_scores`, `standardize_stack_scores` |
| `s` (seed loop) | `seed_index` |
| `ctx`, `rec` | `split_context`, `fold_result` |
| `boot()` | `compute_paired_bootstrap_auc_difference()` |
| `fuse()`, `assemble()` | `fuse_similarities()`, `assemble_heterogeneous_adjacency()` |
| `SEED`, `CACHE`, `GBM`, `BLEND_GRID` | `BASE_SEED`, `CACHE_DIR`, `GBM_PARAMS`, `BLEND_GRID_SIZE` |
| `list_lncRNA_id` | `lncrna_ids` |
| `fold_graph` | `training_graph` (also says which links are hidden) |
| `cutted_graph` | `graph_without_<what was removed>`, e.g. `graph_without_test_links` |

### 9. Moving code from `../ACIIDS2026`

1. Move one module at a time. In that step, only rename. Do not change logic or defaults in the same step.
2. Watch for renames that break things without an error:
   - `nn.Module` attribute names are `state_dict` keys. Renaming them stops saved `.pth` files from loading.
   - Keys inside saved `.npz` files (`rec`, `Lg`) and cache file names change. Old caches then no longer match: delete them and regenerate. Never mix old and new caches.
   - CSV column names and dict keys are read as strings elsewhere (`sets["val"]`, figure scripts). Rename every reader in the same step.
3. Code copied from a published baseline (for example `LDAGM.py`) keeps its authors' names, so it stays comparable with their code. Rename only at the boundary where our code calls it.
4. Check each moved module. With empty caches, run the old and the new code on one split with one seed, and confirm the summary metrics are identical. The reported results must stay bit-identical.
5. Record every rename in `docs/rename_map.md` (old name → new name, per file). This keeps old logs, caches and notes traceable.

### 10. Checklist before finishing a change

- No name from section 5. Every short name and abbreviation is on a section 6 list.
- Every data name gives its entities, its subset or label where relevant, and its kind (section 3).
- Shapes that the name does not give are in the docstring.
- Node ids and indices are kept apart (`*_pairs` and `*_node_id` vs `*_index`).
- Every renamed string key, file name and column is updated in all its readers.
