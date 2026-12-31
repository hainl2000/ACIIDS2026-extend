# Test-negative ratio ablation

Runs our model and nine published baselines on the six leaf splits with a chosen number of test negatives per test
positive (1:x) and a chosen heuristic top rate, and saves every test score so ROC / PR curves can be drawn later.
Written to run on a Linux server with an NVIDIA L40S. **The CUDA paths were not tested**: the Mac this was built on has
no NVIDIA GPU. Everything was tested on the Mac's CPU (see "What was checked").

## What changes, and what does not

- **Only the test negatives change.** Training pairs, training graph and test positives are the split's own, so every
  model trains as in the reported runs. A difference between schemes comes from the evaluation pairs alone.
- **The sets are nested.** Each test set of a scheme holds the split's own test negatives first, then the new ones. On
  the CPU, a deterministic model gives the shared pairs the same scores in every scheme (checked for our model).
- **The reference scheme reproduces the reported runs.** `ratio_1_heuristic_top_10` is the split itself. Its fold
  inputs equal the reported ones array by array, and its scores equal the reported scores.
- **New negatives follow the split's own rules** (`leaf_splits.py`): never a known link, never a "free" pair of the fold
  (below a training leaf of the same lncRNA). Degree-matched negatives are drawn by disease degree. Heuristic negatives
  use the same three heuristics and a sliding top-rate window. Details are in `test_negative_schemes.py`.

### Training negatives among the test negatives

The split's own rules keep a test uniform negative off the training uniform negatives. Every other test negative may
also be a training negative of the fold. On `dataset1_v2026_leaf` fold 1 this holds for 663 of the 1381 heuristic test
negatives (48%), 118 uniform and 113 degree-matched ones. A model trained on those pairs as negatives has seen them.

By default a scheme follows the split's rules, so it differs from the reference only by its ratio and heuristic rate.
`--exclude-training-negatives` builds a scheme in which no test negative is a training negative: the split's own
overlapping negatives are replaced by new draws of their type for the same test positive (a heuristic negative with
the same heuristic turn), the others stay. Its name ends in
`_without_training_negatives`. Every scheme's `test_negatives/<split>_report.json` counts the overlaps per set.

### Repeated test negatives

When a lncRNA has fewer drawable diseases than it needs negatives, the split's rules repeat a pair.
`--drop-repeated-negatives` keeps each pair once per test set (scheme suffix `_without_repeated_negatives`). U, D and H
then may hold a few negatives fewer than 1:x. MIX is drawn without repeats and always holds exactly 1:x: first its D
third, then its H third among the pairs not drawn yet, then its U third the same way. U fills any D or H shortfall, which
has not happened on the six splits. A D or H negative always keeps the lncRNA of its test positive, so a lncRNA's degree
alone cannot separate the positives from the D and H negatives.

### Splits that cannot give 1:x

A test set's shortfall is 1:x minus its number of distinct negatives. When a fold's test set lacks more than
`--max-shortfall-rate` of its negatives (default 0.02), the split is skipped for the scheme. No test negatives or fold
inputs are written for it, its report says why, and `run_ablation.py` logs it and goes on with the other splits.
`summary.md` lists the skipped splits. The reference scheme is never skipped. With the default, the clean schemes
(`--exclude-training-negatives --drop-repeated-negatives`, heuristic top rate 0.10) hold these splits:

| ratio | splits kept | splits skipped (worst fold's D/H shortfall) |
|---|---|---|
| 1:1 | all six | none (`dataset1_v2026_leaf` lacks up to 1.3%) |
| 1:2 | five | `dataset1_v2026_leaf` (2.4%) |
| 1:3 | five | `dataset1_v2026_leaf` (4.3%) |
| 1:4 | `dataset2_v2026_leaf`, `hgcmlda_dataset1_leaf`, `hgcmlda_dataset2_leaf` | `dataset1_v2026_leaf` (6.1%), `lncrnadisease_benchmark_leaf` (3.6%), `mndr_benchmark_leaf` (2.8%) |
| 1:5 | `dataset2_v2026_leaf`, `hgcmlda_dataset1_leaf`, `hgcmlda_dataset2_leaf` | `dataset1_v2026_leaf` (7.9%), `lncrnadisease_benchmark_leaf` (5.9%), `mndr_benchmark_leaf` (3.6%) |
| 1:10 | none | all six (2.3% to 15.2%) |

A D or H negative must come from the diseases its lncRNA is not linked to, and most of them are already training
negatives for a lncRNA with many links. On `dataset1_v2026_leaf`, one lncRNA is linked to 226 of the 412 diseases.

```bash
python3 negative_ratio_ablation/run_ablation.py --python-paths $P --exclude-training-negatives --drop-repeated-negatives
python3 negative_ratio_ablation/run_ablation.py --python-paths $P --test-negative-ratio 3 --exclude-training-negatives \
    --drop-repeated-negatives
```

## Methods

| method | score files | environment | device |
|---|---|---|---|
| `cross_fitted_ldagm` (ours, final variant with early stopping) | `cross_fitted_ldagm` | project | node embeddings on `--device` (CUDA worked on an RTX 3090 before) |
| `cross_fitted_ldagm_without_degree_matched_training_negatives` (ours, ablation) | same name | project | as `cross_fitted_ldagm`: the same node embeddings (shared cache), its pair classifier trained 1:1 on the uniform training negatives only, as the baselines |
| `cross_fitted_ldagm_hidden_dim_<size>`, `cross_fitted_ldagm_node_embedding_dim_<size>` (ours, size ablation) | same names | project | as `cross_fitted_ldagm`; run only when named (`run_dimension_ablation.py`) |
| `cross_fitted_ldagm_hidden_dim_64_<suffix>` (ours at LDAGM width 64, component ablation) | same names | project | as `cross_fitted_ldagm`; run only when named (`run_component_ablation.py`) |

Both runs of our model choose LDAGM's epoch count by early stopping: fitted on 80% of each label's training pairs, the
validation AUC on the other 20% after every epoch (each validation pair read on the chunk graphs where its own link is
hidden), stopped after 20 epochs without a better one (at most 200), then fitted on every training pair for the best
epoch count. The test pairs are never read for this choice. A fold saved with another variant is run again.
| `hgcmlda` (2025) | `hgcmlda` | hgcmlda (torch 1.13) | `--device`; CUDA path untested |
| `vghb` / LDA-VGHB (2024) | `vghb` | vghb_features (TF), vghb_classify (snapml) | CPU |
| `garb` / LDA-GARB (2025) | `garb` | garb | CPU |
| `gchirflda` (2022) | `gchirflda` | project | CPU |
| `hgcgan` / HGC-GAN (2023), paper protocol | `hgcgan_paper` | dgl | CPU (the authors' code has no CUDA) |
| `mmhgan` (2024) | `mmhgan` | dgl | CPU (the authors' code has no CUDA) |
| `ldascgb` / LDA-SCGB (2025) | `ldascgb` | project + ldascgb | CPU |
| `glalda` (2026), paper protocol, patience 30 | `glalda_paper` | dgl | CPU (DGL's CPU build, as on the Mac) |
| `ldagm_original` (2024) | `ldagm_original` | project (+ dgl for its inputs) | CPU |

MVIGCN is left out (no published code). Settings are those of the reported runs (`method_registry.py`). On a server,
most of the speed-up comes from running jobs in parallel on the CPU cores (`--n-jobs`). Only our model and HGCMLDA use
the GPU.

## Running on the server

The authors' code (`negative_ratio_ablation/external/`) and the four published datasets travel in one archive,
`aciids_negative_ratio_ablation_server.tar.gz`, stored in the repository with Git LFS. None of the nine baselines'
repositories has a license. No step needs sudo: clone into a folder you own, over https.

```bash
# on the Mac, after a change to the authors' code or the published datasets
bash negative_ratio_ablation/package_for_server.sh            # -> aciids_negative_ratio_ablation_server.tar.gz
git add aciids_negative_ratio_ablation_server.tar.gz && git commit -m "Server archive" && git push

# on the server; git-lfs without sudo, if it is missing: conda install -y -c conda-forge git-lfs
git lfs install
git clone https://github.com/hainl2000/ACIIDS2026-extend.git && cd ACIIDS2026-extend
git checkout ablation-test && git lfs pull
tar -xzf aciids_negative_ratio_ablation_server.tar.gz         # at the repository root
# without git-lfs, download the archive itself:
#   wget https://media.githubusercontent.com/media/hainl2000/ACIIDS2026-extend/ablation-test/aciids_negative_ratio_ablation_server.tar.gz
bash negative_ratio_ablation/environments/create_server_environments.sh
export CONDA_ENVS_DIR="$(conda info --base)/envs"
bash negative_ratio_ablation/environments/check_server_environments.sh
```

First check the setup on the reference scheme. On the CPU the scores should match the Mac's up to floating-point order.
`check_reference_reproduction.py` prints the differences. It needs the reported scores in `cache/`, so copy them along
if you want this comparison.

```bash
python3 negative_ratio_ablation/run_ablation.py --python-paths negative_ratio_ablation/python_paths/server.json \
    --splits lncrnadisease_benchmark_leaf --folds 1 --n-jobs 8
```

Then the schemes:

```bash
P=negative_ratio_ablation/python_paths/server.json
# 1:5 and 1:10 at the split's heuristic rate (10%), every method, every split, seed 0
python3 negative_ratio_ablation/run_ablation.py --python-paths $P --test-negative-ratio 5  --device cuda --n-jobs 12 --n-gpu-jobs 3
python3 negative_ratio_ablation/run_ablation.py --python-paths $P --test-negative-ratio 10 --device cuda --n-jobs 12 --n-gpu-jobs 3
# another heuristic top rate
python3 negative_ratio_ablation/run_ablation.py --python-paths $P --test-negative-ratio 5 --heuristic-top-rate 0.20 --device cuda --n-jobs 12
# no test negative is a training negative
python3 negative_ratio_ablation/run_ablation.py --python-paths $P --test-negative-ratio 5 --exclude-training-negatives --device cuda --n-jobs 12
# if the CUDA path of a method fails, keep it on the CPU
python3 negative_ratio_ablation/run_ablation.py --python-paths $P --test-negative-ratio 5 --device cuda --cpu-methods hgcmlda
```

Options: `--methods`, `--splits`, `--seeds 0,1,2`, `--folds 1,2`, `--dry-run` (print the commands). A method skips the
folds whose scores are saved, so a stopped run resumes when started again.

Jobs are per (method, split, fold): the five folds of a split run in parallel (HGC-GAN and LDA-SCGB, whose drivers
run a split in one call, keep one job per split). The longest jobs start first (GLALDA and the original LDAGM, the
HGCMLDA datasets first). A split's shared setup (the original LDAGM's input build, GLALDA's inputs) is built once:
the other folds wait for it. None of this changes a result. Most jobs use one core: on the L40S server (30 threads
available) use `--n-jobs 24 --n-gpu-jobs 8` with `OMP_NUM_THREADS=2`.

## Size ablation of our model

This section is the size ablation of the masked VGAE model (LDAGM width 50, until 2026-12-29). The final model's size
ablation is the `ldagm_width` and `node_embedding_size` groups of the component ablation (next section).

`run_dimension_ablation.py` runs our model on the six leaf splits with the clean 1:1 test negatives
(`ratio_1_heuristic_top_10_without_training_negatives_without_repeated_negatives`, the scheme of the 1:1 baseline
table). It changes one size of the final model at a time, to 32, 64, 128, 256 and 512, and keeps the other at the
final model's value:

| dimension | what it sets | final model | methods |
|---|---|---|---|
| `hidden_dim` | LDAGM's width: the 3 scores and the pair's node embeddings are each projected to it, then summed | 50 | `cross_fitted_ldagm_hidden_dim_<size>` |
| `node_embedding_dim` | the masked VGAE's output size (mu); its hidden layer stays 256 wide | 128 | `cross_fitted_ldagm_node_embedding_dim_<size>` (128 is `cross_fitted_ldagm`) |

Everything else is the final model's, early stopping on a validation hold-out included. The final model is run too:
it is the reference of both dimensions, and it keeps its saved folds. A width variant waits for the final model's job on
the same fold, then reads the node embeddings it cached. Give the `--device` of the final model's run (on the server,
`cuda`). A VGAE output size trains its own 21 VGAEs per fold.

```bash
export CONDA_ENVS_DIR="$(conda info --base)/envs" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python3 negative_ratio_ablation/run_dimension_ablation.py --python-paths negative_ratio_ablation/python_paths/server.json \
    --device cuda --n-jobs 24 --n-gpu-jobs 8
# one dimension, or some sizes: --dimensions hidden_dim --sizes 32,512; --dry-run prints the commands
```

That is 270 jobs (9 variants x 6 splits x 5 folds), plus the final model's 30, which end at once when its scores are
saved. A job of our model holds its GPU slot for the whole job, also while its pair classifier trains on the CPU, so a
larger `--n-gpu-jobs` keeps more cores busy. Check the GPU memory (`nvidia-smi`) before raising it. The tables are in
`dimension_ablation_summary.md` and `.csv`, in the scheme's folder (`summarize_dimension_ablation.py`):

- one section per dimension;
- first the mean over the splits where every size is saved, then each split;
- AUC and AUPR of U, D, H and MIX side by side, the best value of a column in bold.

A split whose sizes read embeddings trained on different devices is flagged.

## Component ablation of our model

`run_component_ablation.py` runs, on the six v2026 leaf splits (Fu, Zhou and the four updated datasets) and the clean
1:1 scheme, the reference model and variants that each change one of its settings. Since 2026-12-29 the reference model
is the paper's final model, method `cross_fitted_ldagm_masked_gae` (variant `config.REFERENCE_VARIANT_TAG` =
`three_scores_with_masked_gae_embeddings`): the 3 scores and the node embeddings (size 128) of the masked GAE (the
masked VGAE's layers, masks and reconstruction loss; z = mu, no KL term), cross-fitted with 4 chunks per chunking
scenario, LDAGM width 64, early stopping. Its settings are those of the masked VGAE reference's variant
`masked_gae_with_four_chunks` (run on 2026-12-29), so its 1:1 runs read the same cached node embeddings and give the
same scores. Variant `<reference tag>_<suffix>` runs as method `cross_fitted_ldagm_masked_gae_<suffix>`;
`config.COMPONENT_ABLATION_CHANGES_BY_SUFFIX` lists what each suffix changes.

| group | suffixes | node embeddings |
|---|---|---|
| `cross_fitting` | `without_cross_fitting` (every training pair reads graph 0, where its own link is present), `test_reads_graph_without_test_links` (test pairs read graph 0's embeddings, not the chunk-graph mean) | the reference model's |
| `chunking_scenarios` | `without_<scenario>_chunking` (x4), `equal_version_weights` (1/4 each instead of the weights from rho and s), `<scenario>_chunking_only` (x4) | the reference model's (the chunk graphs do not depend on the weights) |
| `pair_features` | `without_embeddings`, `without_scores`, `without_kronrls_gip_score`, `without_log_three_path_count`, `without_mean_semantic_similarity`, `with_mirna_scores` | the reference model's (none without embeddings) |
| `number_of_chunks` | `two_chunks`, `three_chunks`, `five_chunks` (reference: 4) | own |
| `mask_edge_rate` | `mask_edge_rate_{10,20,30,40}_percent` (reference: 50%) | own |
| `mask_row_rate` | `mask_row_rate_{20,30,40,50}_percent` (reference: 10%) | own |
| `input_masking` | `without_row_masking` (only the random 50% of the edges hidden, mask row rate 0), `without_input_masking` (`unmasked_gae`: the whole adjacency as input, every association-block entry scored) | own |
| `embedding_encoder` | `with_gcn_encoder` (two-layer GCN of Kipf and Welling), `with_relational_gcn_encoder` (two-layer relational GCN: own weights and mean normalisation per relation, plus a self term); reference: the MLP | own |
| `training_negatives` | `without_degree_matched_training_negatives` (the pair classifier trained 1:1 on the uniform training negatives, as the baselines) | the reference model's |
| `node_embedding_objective` | `with_kl_term` (the masked VGAE: the reparameterised sample and the KL term added back) | own |
| `ldagm_width` | `hidden_dim_{32,128,256,512}` (reference: 64) | the reference model's |
| `node_embedding_size` | `node_embedding_dim_{32,64,256,512}` (reference: 128) | own |

The two size groups are the final model's size ablation (the earlier one, `run_dimension_ablation.py`, is of the masked
VGAE model of width 50). Every ablation job waits for the reference model's job on its fold. The mask rates, the encoder
and the output size are in the cache names and hashes of the masked GAE (and VGAE) when they differ from 0.5, 0.1, the
MLP and 128 (`masked_gae_mask_edge_rate0.2_cuda_...`, `masked_gae_gcn_encoder_cuda_...`,
`masked_gae_embedding_dim32_cuda_...`), so these variants never read the reference model's embeddings; with the
defaults the names are those of the existing caches (checked against the code before the change).

The two encoders keep the MLP's sizes (hidden layer 256, embedding 128), masks, decoder, loss and settings; only the
encoder changes (`config.VGAE_ENCODERS`, `masked_vgae.MaskedGCNVGAE`, `masked_vgae.MaskedRelationalGCNVGAE`). Both have
one hidden layer: nodes are featureless (X = I), so one GCN layer is a linear map of the normalised adjacency rows,
much like the MLP, and two propagation steps already reach 99.5-99.8% of the nodes of the fused graph. The relational
GCN is the fair version of the GCN: with D^-1/2 (A + I) D^-1/2, the dense similarity blocks carry 83-94% of a lncRNA's
message (Fu, Zhou leaf, fold 1), its own lncRNA-disease links 3-13%.

```bash
export CONDA_ENVS_DIR="$(conda info --base)/envs" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python3 negative_ratio_ablation/run_component_ablation.py --python-paths negative_ratio_ablation/python_paths/server.json \
    --device cuda --n-jobs 24 --n-gpu-jobs 8
# some groups: --groups cross_fitting chunking_scenarios; MNDR v2026 needs --max-shortfall-rate 0.07 at 1:1 (the runner
# of the next section runs it in a call of its own); --dry-run prints the commands
```

That is 1290 jobs (43 methods x 6 splits x 5 folds). The tables are in `component_ablation_summary.md` and `.csv`, and
the paired differences in `component_ablation_paired_differences.csv`, in the scheme's folder
(`summarize_component_ablation.py`):

- one section per group: the mean over the splits where every variant of the group is saved, then each split;
- per variant, the difference from the reference model on the same folds (AUC MIX and AUC D), the folds where it is
  better and the Wilcoxon signed-rank p;
- the validation AUC (best epoch of early stopping on the validation hold-out of the training pairs, no test pair read),
  on which a setting of the sensitivity groups can be chosen.

The component ablation of the masked VGAE reference (methods `cross_fitted_ldagm_hidden_dim_64_<suffix>`, runs of
2026-12-23 to 2026-12-29, in `Results/component_ablation_and_case_study/`) is no longer registered: docs/rename_map.md
(2026-12-29) names the commit that has it.

## Leaf splits with completed labels (sensitivity)

The Fu split completes its labels by the true-path rule before the split (each labelled pair also labels every
Disease-Ontology ancestor of its disease), as its labels were built that way. The five other datasets record each
association at the disease studied, and their leaf splits keep these labels as recorded. `build_completed_leaf_splits.py`
builds the other choice for them: `<dataset>_completed_leaf`, the leaf split of `<dataset>_leaf` after the completion,
next to it in `data/our_dataset` or `data/paper_datasets`, with the same inputs and seed. The completion adds ancestors,
never descendants, so the leaves and their folds are those of `<dataset>_leaf` (checked by the script): every fold has
the same test leaves, and only the labelled ancestors that a test leaf takes along into the test set change.

| split | recorded labels | completed | test positives per fold (as recorded -> completed) |
|---|---|---|---|
| `dataset2_v2026_completed_leaf` | 4666 | +6506 | 905 -> 1943 |
| `lncrnadisease_benchmark_completed_leaf` | 605 | +266 | 116 -> 153 |
| `mndr_benchmark_completed_leaf` | 1529 | +529 | 292 -> 369 |
| `hgcmlda_dataset1_completed_leaf` | 4517 | +5149 | 888 -> 1620 |
| `hgcmlda_dataset2_completed_leaf` | 7862 | +10354 | 1554 -> 3225 |

On the server (project environment for the build; about 30 s):

```bash
export CONDA_ENVS_DIR="$(conda info --base)/envs" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
"$CONDA_ENVS_DIR/aciids_project/bin/python" negative_ratio_ablation/build_completed_leaf_splits.py
python3 negative_ratio_ablation/run_ablation.py --python-paths negative_ratio_ablation/python_paths/server.json \
    --test-negative-ratio 1 --heuristic-top-rate 0.1 --exclude-training-negatives --drop-repeated-negatives \
    --methods all --splits completed --device cuda --n-jobs 24 --n-gpu-jobs 8
```

The build also links each new split into `external/old_repo/our_dataset/`, where the old repo's baselines read
their splits. `--splits completed` stands for the five new splits (`--splits all` stays the six leaf splits), and
run_ablation.py builds their test negatives and fold inputs in the scheme first. Their results go into the same scheme
folder, and `summary.md` shows them after the six leaf splits. A split already built is kept; `--rebuild` builds it
again (deterministic: the same files).

## Outputs

Everything of a scheme is in `cache/negative_ratio_ablation/<scheme>/` (`scheme_layout.py`):

| path | content |
|---|---|
| `results/<method>/<method>_<split>_seed<k>_fold<k>.npz` | `<test set>_scores`, `<test set>_labels` for `test_uniform`, `test_degree_matched`, `test_heuristic`, `test_mixed`: the inputs of ROC / PR curves |
| `results/<method>/..._fold<k>.json` | AUC and AUPR of these scores, run details |
| `summary.csv`, `summary.md` | fold-mean AUC / AUPR per method, split and test set, next to the degree rule |
| `test_negatives/<split>_fold<k>.npz`, `<split>_report.json` | the scheme's test negatives; counts, repeated pairs, overlaps with training negatives, heuristic mix |
| `fold_inputs/` | the fold inputs every baseline reads (`published_baselines/fold_arrays.py` format) |
| `logs/` | `run_<time>.log` per run, one log per method, split and seed |

Loading the scores of one fold for a curve:

```python
import numpy as np
from sklearn.metrics import roc_curve, precision_recall_curve
fold_scores = np.load("cache/negative_ratio_ablation/ratio_5_heuristic_top_10/results/glalda_paper/"
                      "glalda_paper_dataset1_v2026_leaf_seed0_fold1.npz")
false_positive_rates, true_positive_rates, _ = roc_curve(fold_scores["test_mixed_labels"], fold_scores["test_mixed_scores"])
```

### Pair-level predictions of every scheme, without the fold inputs

A scheme's folder is large because its `fold_inputs/` hold the graph matrices (about 1 GB per scheme). To take only the
predictions, run on the server (project environment):

```bash
python negative_ratio_ablation/export_pair_predictions.py                 # every scheme with results
python negative_ratio_ablation/export_pair_predictions.py <scheme> ...    # or some schemes
```

It writes, per scheme, into `cache/pair_predictions/`:

| file | content |
|---|---|
| `<scheme>_pair_predictions.csv.gz` | one row per (split, seed, fold, test set, pair): `scheme`, `split`, `seed`, `fold`, `test_set`, `paper_label`, `lncrna_index`, `disease_index`, `lncrna_name`, `disease_name`, `label`, then one `<method>_score` column per method (empty where the method has no saved fold) |
| `<scheme>_saved_folds.csv` | one row per (split, method, seed): the folds exported |

The scores are those of `results/<method>/*.npz`, in the row order of the fold inputs' test pairs; the saved labels are
checked against these pairs, and a fold whose labels differ is left out with a warning. Each method keeps its own scale
(our model: logits). On the Mac, the AUC recomputed from the exported rows equals the saved AUC for all 128 folds and
test sets of the local runs. At 1:1 (clean scheme, six splits) a file is about 7 MB with ten methods; the rows grow
with the ratio (one positive and x negatives per test positive). Download the folder alone:

```bash
rsync -av hainl20@<server>:/home/hainl20/work/ACIIDS2026-extend/cache/pair_predictions/ cache/pair_predictions/
```

## Limits of the ratio

Degree-matched and heuristic negatives are drawn per lncRNA, among the diseases it is not linked to, outside the free
pairs. A lncRNA with many test positives can run out of candidates. A draw then repeats a pair, as the split's own rules
do, and the report counts these repeats. Measured on `dataset1_v2026_leaf` fold 1 at 1:5: 252 repeated degree-matched
pairs of 6905 with the default rules, 544 when training negatives are excluded. Uniform negatives (drawn over the whole
matrix) never repeat at these ratios. The heuristic top rate does not change how many candidates there are, because the
window slides over the remaining candidates. It only changes how hard the negatives are.

## What was checked (on the Mac, CPU, 2026-12-20)

- Reference scheme, fold inputs: equal to the reported ones, all arrays (`dataset1_v2026_leaf`,
  `lncrnadisease_benchmark_leaf`).
- Reference scheme, scores: all ten methods reproduce the reported scores bit for bit on `lncrnadisease_benchmark_leaf`
  fold 1 (HGC-GAN: all five folds) (`check_reference_reproduction.py`). GLALDA and the five old-repo methods were run
  through `external/old_repo`, the layout of the server archive.
- Heuristic sampler: the rewritten one returns exactly what `leaf_splits.draw_heuristic_negative_pairs` returns (Fu,
  Zhou).
- 1:5 on `lncrnadisease_benchmark_leaf` fold 1: all ten methods ran and saved 115 positives + 575 negatives per test
  set; our model keeps the scores of the shared pairs.

Not checked: CUDA, the server environments (`environments/`), the Linux builds of snapml and DGL.

On a Mac, keep it awake during a long run (`caffeinate -is python3 negative_ratio_ablation/run_ablation.py ...`). The
check above ran while the Mac slept between 22:08 and 23:30, which stretched three jobs from minutes to up to 50 min.

## Files

| file | role |
|---|---|
| `run_ablation.py` | entry point: builds the scheme, runs the jobs, writes the summary |
| `test_negative_schemes.py` | builds a scheme's test negatives and fold inputs |
| `method_registry.py` | the methods: environments, commands, devices, settings |
| `run_our_model.py` | our model on a scheme (project environment) |
| `scheme_layout.py` | scheme names and folders, the environment variables that point the code at a scheme |
| `summarize_ablation.py` | the scheme's tables |
| `run_dimension_ablation.py`, `summarize_dimension_ablation.py` | size ablation of our model on the 1:1 clean scheme, and its tables |
| `run_component_ablation.py`, `summarize_component_ablation.py` | component ablation of our model at LDAGM width 64 on the 1:1 clean scheme, and its tables |
| `build_completed_leaf_splits.py` | the five direct-annotation leaf splits with true-path completed labels (sensitivity) |
| `export_pair_predictions.py` | every scheme's test predictions, one row per pair and one column per method, in one small file per scheme |
| `check_reference_reproduction.py` | compares the reference scheme's scores with the reported ones |
| `prepare_external_code.py`, `package_for_server.sh` | the archive for the server (old-repo runners, authors' code, data) |
| `environments/`, `python_paths/` | server environments and the interpreter of each environment key |

The baselines run through their existing drivers in `published_baselines/`. Three small changes made those drivers
scheme-aware, each with unchanged defaults, so the reported runs are unaffected:

- environment overrides in `fold_arrays.py`, `dataset_files.py` and `old_repo_baselines.py`;
- a device switch in `run_hgcmlda.py`;
- a CUDA switch in `run_old_repo_glalda.py`.

## Updated datasets (v2026)

`published_baselines/build_updated_paper_datasets.py` writes `data/paper_datasets/<dataset>_v2026/` and
`<dataset>_v2026_leaf/` for the four published datasets: the same lncRNAs and diseases, with the lncRNA-disease links
of the newer release of the database each was built from (LncRNADisease v3.0 for LncRNADisease and HGCMLDA-D1,
RNADisease v4.0 for MNDR and HGCMLDA-D2), publications reporting more than 20 lncRNAs for one disease left out. The
published folders are untouched. `scheme_layout.UPDATED_LEAF_SPLIT_NAMES` (`--splits updated`) are their leaf splits;
`--splits v2026` adds our Fu and Zhou splits.

`run_updated_dataset_experiments.py` runs, one stage after another, everything the paper needs for the final model
(`cross_fitted_ldagm_masked_gae`, previous section) on the six v2026 splits, in three parts (`--parts`):

- `main`: at 1:1 the final model and the nine baselines on the six splits; at 1:2 to 1:5 the same on the four updated
  splits and Fu, a split kept when no fold lacks more than 3% of its negatives, and on Zhou in stages of its own that
  keep the 2% of its saved test negatives (so they are never rebuilt). MNDR v2026 at 1:1 runs in a stage of its own
  that allows 7%: its worst fold lacks 6.8% of its D and H negatives at 1:1 (MIX stays exactly 1:1, filled with U), and
  it stays in the main table. The baselines' runs are kept (their folds skip).
- `ablation`: the component ablation of the previous section at 1:1 (MNDR v2026 again in a stage of its own at 7%).
- `case_study`: `run_case_study.py` on Zhou with the final model, seeds 0 to 4.
- `random_split` (runs only when `--parts` names it): at 1:1 the final model and the five baselines of the paper's
  main table (HGC-GAN, LDAGM, LDA-VGHB, HGCMLDA, GLALDA) on the six random splits (`--splits random`, built by
  `build_random_splits.py`), seed indices `--random-split-seeds` (default 0,1,2). The random splits are not in git: a
  missing one is built first, then the index files of the six are checked against `random_split_index_digests.json`
  (the build of 2026-12-31 on the Mac; the run stops when one differs, unless `--skip-split-check`). A build on
  another machine can differ in `index/negH_fold<k>.npy`: the heuristic negatives take the top candidates in the order
  of `np.argsort`, whose order of tied scores depends on the CPU's sort routine (the server's build of 2027-01-01
  differed). The Mac's folders are the reference, as for the leaf splits: copy them to the server first (a tar of the
  twelve random and cold-start folders, extracted at the repository root), and the run only checks them. MNDR v2026
  random lacks 5.8% of its D and H negatives at 1:1, so it has a stage of its own at 7%, as MNDR v2026 leaf.
- `leaf_split_seeds` (runs only when `--parts` names it): the same six methods at 1:1 on the six leaf splits with seed
  indices `--leaf-split-seeds` (default 1,2). Seed index 0 (base seed 42) is the main part's run; index k gives each
  method its own seeds, such as 42 + fold + 1000 k.
- `cold_start` (runs only when `--parts` names it): the same six methods at 1:1 on the six cold-start lncRNA splits
  (`--splits cold_start`, `<dataset>_v2026_cs`: every association of a test lncRNA is a test pair), seed indices
  `--cold-start-seeds` (default 0,1,2). `build_cold_start_splits.py` builds them (the procedure of the old repo's
  `build_eval_splits.py`; on Fu and Zhou its index files equal the old cold-start splits file by file), as the
  random splits: built when missing, then checked against `cold_start_split_index_digests.json`. Every test pair is a
  pair of a test lncRNA without any training link. MNDR v2026 cold-start lacks 6.0% of its D and H negatives at 1:1
  (Fu 1.7%, the others none): a stage of its own at 7%.

Then the summaries and the pair predictions of every scheme run (`cache/pair_predictions/`). The script links the four
updated splits (and, with `random_split` or `cold_start`, the six random or cold-start splits) into
`external/old_repo/our_dataset/` for the old repo's baselines.

```bash
export CONDA_ENVS_DIR="$(conda info --base)/envs" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python3 negative_ratio_ablation/run_updated_dataset_experiments.py --python-paths negative_ratio_ablation/python_paths/server.json \
    --device cuda --n-jobs 24 --n-gpu-jobs 8
# some parts or ratios only: --parts main --ratios 1; --dry-run prints the commands
# the random splits (seeds 0, 1, 2), two more seeds on the leaf splits (1, 2) and the cold-start splits (0, 1, 2),
# 2027-01-01:
python3 negative_ratio_ablation/run_updated_dataset_experiments.py --python-paths negative_ratio_ablation/python_paths/server.json \
    --parts random_split,leaf_split_seeds,cold_start --device cuda --n-jobs 24 --n-gpu-jobs 8
```

The updated datasets are denser, so fewer of them can give the clean higher ratios (worst fold's D/H shortfall):
LncRNADisease v2026 and MNDR v2026 only 1:1 (3.4% and 9.7% short at 1:2; MNDR v2026 is already 6.8% short at 1:1,
allowed by its own stage), HGCMLDA-D1 v2026 and HGCMLDA-D2 v2026 every
ratio up to 1:5 (2.3% and 2.6% short at 1:5, within 3%), Fu 1:1 and 1:2 (2.4% short at 1:2, 4.3% at 1:3), Zhou every
ratio (within 2%). The final model's jobs: 30 at 1:1, 20 at 1:2 (D1, D2, Fu, Zhou) and 15 at each of 1:3 to 1:5 (D1,
D2, Zhou), plus the baselines not saved yet (MNDR v2026, the five GLALDA folds that failed on 2026-12-29); then 1260
ablation jobs and the case study.

`estimate_remaining_run_time.py <log>` estimates when the run (or one `run_ablation.py` call) ends from its log: the
current stage's jobs are replayed on its workers and GPU slots with the durations of the jobs already finished, then
the later stages (a split setup such as LDAGM's input build runs once per split and is left out of their durations). Checked on the 2026-12-23 component ablation (840 jobs, ended 19:40): estimated end 20:46 at 15:50,
19:19 at 17:35, 19:38 at 18:35, 19:47 at 19:20.

`compare_final_model_with_baselines.py` reads the clean schemes' `summary.csv` and `summary.md` (1:1 to 1:5, changes
nothing) and prints, per ratio and split, the final model's AUC and AUPR on U, D, H and MIX with its rank among the nine
baselines and the degree rule and its margin over the best of them; then how many D / H / MIX cells it is first on, the
cells where it is not, and the splits without its results (with the shortfall that skipped them). `--method` ranks
another method of ours (such as `cross_fitted_ldagm_hidden_dim_64`, the masked VGAE reference), `--scheme-root-dir`
reads summaries copied elsewhere (a downloaded archive's `cache/negative_ratio_ablation`).
