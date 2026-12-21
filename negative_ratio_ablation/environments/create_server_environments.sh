#!/bin/bash
# Conda environments of the ablation on a Linux x86_64 server with an NVIDIA GPU (written for an L40S, compute
# capability 8.9; NOT tested here: this Mac has no NVIDIA GPU). The package versions are those of the reported runs'
# environments on the Mac (python_paths/mac.json), with the CUDA builds of torch.
#
#   bash negative_ratio_ablation/environments/create_server_environments.sh            every environment
#   bash negative_ratio_ablation/environments/create_server_environments.sh dgl garb   some of them
#
# Then set CONDA_ENVS_DIR (python_paths/server.json reads it):  export CONDA_ENVS_DIR="$(conda info --base)/envs"
#
# CUDA wheels: torch 2.2.x on PyPI is built for CUDA 12.1 (runs on an L40S with a driver >= 530). The torch of
# aciids_project (torch>=2.8, from PyPI) is a CUDA 13 build from torch 2.15 on, which needs a recent driver: see
# check_server_environments.sh (torch.cuda.is_available()). DGL is the CPU build of the dglteam conda channel (label
# th22_cpu): its wheel index data.dgl.ai is gone. Check every environment with
#   bash negative_ratio_ablation/environments/check_server_environments.sh
set -euo pipefail
requested_environments=("$@")
[ ${#requested_environments[@]} -gt 0 ] || requested_environments=(project dgl hgcmlda garb vghb_features vghb_classify ldascgb)
eval "$(conda shell.bash hook)"

install_into_environment() {   # name, then pip arguments; pip runs in the activated environment, so its download
  local environment_name=$1; shift   # progress shows live (conda run holds the output until the command ends)
  set +u; conda activate "$environment_name"; set -u
  python -m pip install "$@"
  set +u; conda deactivate; set -u
}

create_environment() {   # name, python version, then pip arguments; an existing environment is kept and completed,
  local environment_name=$1 python_version=$2; shift 2   # so a stopped run can be started again
  if conda env list | awk '{print $1}' | grep -x "$environment_name" > /dev/null; then
    echo "== $environment_name exists: installing what is missing"
  else
    echo "== creating $environment_name (python $python_version)"
    conda create -y -n "$environment_name" "python=$python_version" pip
  fi
  install_into_environment "$environment_name" --upgrade pip
  install_into_environment "$environment_name" "$@"
}

for environment_key in "${requested_environments[@]}"; do
  case "$environment_key" in
    project)   # our model, GCHIRFLDA, the LDA-SCGB and LDAGM drivers (requirements.txt; torch with CUDA 12.x)
      create_environment aciids_project 3.11 numpy==2.4.6 pandas==3.1.1 scikit-learn==1.9.1 lightgbm==4.7.0 \
        xgboost==3.2.0 networkx==3.6.1 obonet==1.3.0 scipy "torch>=2.8" \
        matplotlib==3.11.2 ;;   # matplotlib: the original LDAGM's GCN-AE notebook (obtain_nonlinear_features)
    dgl)       # HGC-GAN, MMHGAN, GLALDA, and the original LDAGM's input preparation (numpy < 2: np.mat)
      create_environment aciids_dgl 3.10 torch==2.2.0 numpy==1.26.4 scipy==1.13.1 pandas==2.2.2 scikit-learn==1.5.1 \
        networkx==3.3 h5py==3.11.0 openpyxl==3.1.5 matplotlib==3.9.2 psutil requests tqdm pyyaml==6.0.1 \
        pydantic==2.12.5 obonet==1.1.1   # import dgl also loads yaml and pydantic (graphbolt); obonet: the original
                                         # LDAGM's data_preprocessing notebook (ldagm_prep); the Mac's versions
      # DGL's wheel index data.dgl.ai no longer resolves (NXDOMAIN, 2026-12-21): DGL 2.2.0 for torch 2.2, CPU build
      # (as on the Mac; HGC-GAN and MMHGAN have no CUDA path, GLALDA runs on the CPU), from the dglteam conda channel,
      # without its conda dependencies (numpy, scipy, ... come from pip above, and a conda numpy 2 would break torch
      # 2.2); torchdata 0.7.1 without its torch pin, as on the Mac. The CUDA build (label th22_cu121) needs
      # libnvrtc.so.12 on the loader path, which pip's torch does not put there.
      conda install -y -n aciids_dgl -c dglteam/label/th22_cpu "dgl=2.2.0.th22.cpu" --no-deps
      install_into_environment aciids_dgl torchdata==0.7.1 --no-deps ;;
    hgcmlda)   # torch 1.13.1 + CUDA 11.7, as their code; if it does not run on the GPU, use --cpu-methods hgcmlda
      create_environment aciids_hgcmlda 3.8 numpy==1.24.4 pandas==2.0.3 scikit-learn==1.3.2 scipy==1.10.1
      install_into_environment aciids_hgcmlda torch==1.13.1 --extra-index-url https://download.pytorch.org/whl/cu117 ;;
    garb)
      create_environment aciids_garb 3.10 torch==2.2.2 xgboost==2.0.0 numpy==1.23.5 pandas==2.1.4 \
        scikit-learn==1.3.0 scipy==1.10.1 networkx==3.4.2 tqdm optuna==3.6.1 ;;   # optuna: main.robustxgb_binary
    vghb_features)   # the VGAE features of LDA-VGHB (TensorFlow 2.16, as on the Mac)
      create_environment aciids_vghb_features 3.10 tensorflow==2.16.2 numpy==1.26.4 scipy==1.11.4 pandas==2.1.4 h5py ;;
    vghb_classify)   # snapml boosting of LDA-VGHB (Linux x86_64 wheels; on the Mac it needed an x86 environment)
      create_environment aciids_vghb_classify 3.10 snapml==1.17.2 numpy==1.26.4 scipy==1.11.4 scikit-learn==1.3.2 \
        pandas==2.1.4 ;;
    ldascgb)   # LDA-SCGB's own library versions (Python 3.9, scikit-learn 1.3.0)
      create_environment aciids_ldascgb 3.9 numpy==1.23.5 scipy==1.10.1 scikit-learn==1.3.0 pandas==2.1.4 joblib ;;
    *) echo "unknown environment $environment_key" >&2; exit 1 ;;
  esac
done
echo "done; now: export CONDA_ENVS_DIR=\"$(conda info --base)/envs\""
