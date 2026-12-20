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
overlapping negatives are replaced by new draws of their type for the same test positive. Its name ends in
`_without_training_negatives`. Every scheme's `test_negatives/<split>_report.json` counts the overlaps per set.

## Methods

| method | score files | environment | device |
|---|---|---|---|
| `cross_fitted_ldagm` (ours, final variant) | `cross_fitted_ldagm` | project | node embeddings on `--device` (CUDA worked on an RTX 3090 before) |
| `hgcmlda` (2025) | `hgcmlda` | hgcmlda (torch 1.13) | `--device`; CUDA path untested |
| `vghb` / LDA-VGHB (2024) | `vghb` | vghb_features (TF), vghb_classify (snapml) | CPU |
| `garb` / LDA-GARB (2025) | `garb` | garb | CPU |
| `gchirflda` (2022) | `gchirflda` | project | CPU |
| `hgcgan` / HGC-GAN (2023), paper protocol | `hgcgan_paper` | dgl | CPU (the authors' code has no CUDA) |
| `mmhgan` (2024) | `mmhgan` | dgl | CPU (the authors' code has no CUDA) |
| `ldascgb` / LDA-SCGB (2025) | `ldascgb` | project + ldascgb | CPU |
| `glalda` (2026), paper protocol, patience 30 | `glalda_paper` | dgl | `--device`; CUDA path untested |
| `ldagm_original` (2024) | `ldagm_original` | project (+ dgl for its inputs) | CPU |

MVIGCN is left out (no published code). Settings are those of the reported runs (`method_registry.py`). On a server,
most of the speed-up comes from running jobs in parallel on the CPU cores (`--n-jobs`). Only our model, HGCMLDA and
GLALDA can use the GPU.

## Running on the server

Repository (public) and archive. The authors' code has no license, so it is not committed. It travels in an archive
together with the published datasets.

```bash
# on the Mac
bash negative_ratio_ablation/package_for_server.sh            # -> aciids_negative_ratio_ablation_server.tar.gz
scp aciids_negative_ratio_ablation_server.tar.gz <server>:

# on the server
git clone git@github.com:hainl2000/ACIIDS2026-extend.git && cd ACIIDS2026-extend
git checkout ablation-test
tar -xzf ~/aciids_negative_ratio_ablation_server.tar.gz       # at the repository root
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
python3 negative_ratio_ablation/run_ablation.py --python-paths $P --test-negative-ratio 5 --device cuda --cpu-methods hgcmlda glalda
```

Options: `--methods`, `--splits`, `--seeds 0,1,2`, `--folds 1,2`, `--dry-run` (print the commands). A method skips the
folds whose scores are saved, so a stopped run resumes when started again. Each method keeps its own thread settings,
so `--n-jobs` of about half the cores leaves room for them.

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
| `check_reference_reproduction.py` | compares the reference scheme's scores with the reported ones |
| `prepare_external_code.py`, `package_for_server.sh` | the archive for the server (old-repo runners, authors' code, data) |
| `environments/`, `python_paths/` | server environments and the interpreter of each environment key |

The baselines run through their existing drivers in `published_baselines/`. Three small changes made those drivers
scheme-aware, each with unchanged defaults, so the reported runs are unaffected:

- environment overrides in `fold_arrays.py`, `dataset_files.py` and `old_repo_baselines.py`;
- a device switch in `run_hgcmlda.py`;
- a CUDA switch in `run_old_repo_glalda.py`.
