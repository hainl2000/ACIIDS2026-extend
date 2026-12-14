# Cross-fitted LDAGM for lncRNA–disease association prediction

Code of the extended version of our ACIIDS 2026 paper. The task is link prediction on a lncRNA / disease / miRNA heterogeneous graph. The model is the LDAGM gated network, run on two inputs: cross-fitted node embeddings (masked VGAE or GraphMAE) and structural scores of each lncRNA–disease pair. Each pair's training version is drawn every epoch from chunk graphs that hide its own link.

## Setup

You need Python 3.11 or later. By default everything runs on the CPU. With `--device cuda`, the node-embedding models run on an NVIDIA GPU instead (see [GPU](#gpu)).

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data

`data/` holds everything the code reads (78 MB):

- **`data/our_dataset/<split>/`**, one folder for each of the three splits (`dataset2_v2026`, `dataset1_v2026_leaf`, `dataset2_v2026_leaf`). Each folder holds:
  - the lncRNA–disease, lncRNA–miRNA and miRNA–disease associations, from Lnc2Cancer 3.0, LncRNADisease, ENCORI and HMDD v4.0 (each split's `build_report.txt` gives the details);
  - the similarity matrices;
  - the indices of the folds and of the negative pairs.

  The terms of use of these databases apply to the association data.
- **`data/doid.obo`**: the Disease Ontology, release 2026-08-31 (https://github.com/DiseaseOntology/HumanDiseaseOntology).

To read the data from somewhere else, pass `--dataset-dir` and `--disease-ontology-obo` to `run_experiments.py`, or set the environment variables `ACIIDS_DATASET_DIR` and `ACIIDS_DISEASE_ONTOLOGY_OBO_PATH`.

## Running the experiments

`run_experiments.py` runs every variant on every split and fold, in parallel. It logs the run and packages the results at the end.

```bash
# list the jobs without running them
python run_experiments.py --dry-run

# everything (28 variants x 3 splits x 5 folds), one job per CPU
nohup python run_experiments.py > run.out 2>&1 &

# a subset: tags or shell patterns of config.VARIANTS_BY_TAG, chosen splits, 6 parallel jobs
python run_experiments.py --variants "five_features_with_graphmae_*" --splits dataset2_v2026 --n-jobs 6
```

Other options:

- `--with-periodic-sensitivity`: also run the sensitivity sweep of the periodic score encoding (`run_periodic_sensitivity.py`).
- `--package-node-embeddings`: put the trained node embeddings (several hundred MB) into the results archive as well.
- `--skip-validation`: skip the validation AUC of the linear variants.

Things to know before a long run:

- **Duration.** A full run takes about 13–15 hours on an 8-core laptop, and less with more cores. The GraphMAE variants take most of the time: every graph trains its own GraphMAE, and there are four encoder sizes.
- **Resuming.** Every finished result is cached in `cache/`. If a run is stopped, start the same command again and it continues where it stopped.
- **Keeping the machine awake.**
  - macOS: prefix the command with `caffeinate -i` and keep the lid open.
  - Linux: use `nohup`, or `systemd-inhibit` on a desktop.
- **Results are machine-specific.** They match each other within one machine. Across machines with other hardware or library builds they can differ in the last digits, so do not mix the `cache/` folders of two machines.

## GPU

`--device cuda` (or `cuda:<k>`) moves the node-embedding models to the GPU: the masked VGAE, the structured-mask VGAE and GraphMAE. They take most of the run time. The pair classifier stays on the CPU, one thread per job, because a GPU does not speed up a network that small.

Each job first trains its fold's embeddings. Its classifier commands then read the cached embeddings and run in parallel on the free workers. At most `--n-gpu-jobs` processes (default 8) train on the GPU at a time. Each takes about 1–1.5 GB of GPU memory, so 8 fit on a 24 GB card, and a GPU is saturated by about that many anyway. Meanwhile, the other workers run classifier commands on the CPU. Check the memory with `nvidia-smi` during the quick test, and raise `--n-gpu-jobs` if there is room.

Set `--n-jobs` to the number of vCPUs you rented. In a container, `nproc` and `os.cpu_count()` often report the whole host, for example 256, and the default `--n-jobs` would then start that many jobs.

On a GPU image that comes with a CUDA build of torch, such as PyTorch 2.8.0 with CUDA 12.8, keep that torch. `pip install -r requirements.txt` leaves it in place, because `requirements.txt` asks only for `torch>=2.8`. Results from another torch version can differ in the last digits (torch 2.8.0 against 2.15.0: the same CPU embeddings, test AUCs within about 0.001).

```bash
# check that torch sees the GPU (if not, install the CUDA build of torch from https://pytorch.org/get-started/locally/;
# an RTX 5090 needs a build for CUDA 12.8 or later)
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"

# quick test: one fold of one GraphMAE variant, then read logs/experiments/<run id>/run.log
python run_experiments.py --device cuda --n-jobs 32 --n-gpu-jobs 8 --variants five_features_with_graphmae_embeddings --splits dataset2_v2026 --folds 1

# everything: --n-jobs = rented vCPUs
nohup python run_experiments.py --device cuda --n-jobs 32 --n-gpu-jobs 8 > run.out 2>&1 &
```

On a GPU, the embedding part takes a fraction of its CPU time. The classifier part, about 10 CPU-core hours in all, then sets the duration, so give `--n-jobs` the number of CPU cores.

Embeddings trained on a GPU differ from CPU ones in the last digits:

- **Caches:** GPU embeddings, and the results of the variants that read them, are cached under their own names (`..._cuda...`), so they never mix with CPU ones. Every fold result also records its `embedding_device`.
- **Determinism:** the embedding training runs with `torch.use_deterministic_algorithms(True, warn_only=True)` and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. An operation without a deterministic CUDA kernel prints a warning in the job's log.
- **Comparisons:** compare variants within one run, on one device.

## Output (what to send back)

`logs/experiments/<run id>/` holds the logs of a run:

- `run.log`: the machine, the library versions, the settings, every job's start, end, duration and exit code, and the summary tables.
- `jobs/<split>_fold<k>_<embeddings>/<index>_<command>.log`: the full output of each command, with its exit code and duration (index `00` is the embedding training).

`logs/cross_fitted_ldagm/` holds the summaries:

- `summary_<split>.csv`: fold-mean test AUC and AUPR per variant and test set (U, D, H, MIX).
- `validation_summary.csv`: fold-mean validation AUC of the linear variants. Model choices are made on this file.

**Send back `results_<run id>.tar.gz`.** The runner writes it in the repository root at the end. It contains the fold results (test logits and labels), the validation results, the summaries and the run's logs.

## Layout

| File | Content |
|---|---|
| `config.py` | Every setting, and the experiment variants (`VARIANTS_BY_TAG`, each with a one-line description) |
| `dataset_files.py` | Reading the split folders: pairs, folds, test sets, graphs |
| `chunk_cross_fitting.py` | Chunk graphs of the four removal scenarios and the version weights |
| `cross_fitted_embeddings.py`, `masked_vgae.py`, `graphmae_without_dgl.py` | Node embeddings per graph (masked VGAE, structured-mask VGAE, GraphMAE), rotated onto graph 0 |
| `stack_features.py`, `similarities.py`, `disease_ontology.py` | The 13 structural scores, the similarities and the Disease Ontology |
| `cross_fitted_ldagm.py`, `periodic_feature_embedding.py`, `LDAGM.py` | The pair classifier |
| `run_cross_validation.py` | One variant on one split, fold by fold, plus the validation AUC |
| `run_periodic_sensitivity.py` | Sensitivity of the periodic encoding to sigma, k and d |
| `run_experiments.py` | Everything above in parallel, with logs and the results archive |
| `docs/rename_map.md` | Names of the original code, and every later change |
| `run_*.sh` | The shell scripts of the authors' own runs (macOS paths) |

## Third-party code

- `LDAGM.py` is copied unchanged from https://github.com/wwhy6/LDAGM.
- `graphmae_without_dgl.py` ports GraphMAE from https://github.com/THUDM/GraphMAE (MIT licence, Copyright (c) 2022 THUDM) to plain PyTorch, without DGL.
