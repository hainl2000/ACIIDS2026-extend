#!/bin/bash
# Import check of every environment of python_paths/server.json, and of the GPU where a method can use it.
#   export CONDA_ENVS_DIR="$(conda info --base)/envs"; bash negative_ratio_ablation/environments/check_server_environments.sh
set -uo pipefail
: "${CONDA_ENVS_DIR:?set CONDA_ENVS_DIR, e.g. export CONDA_ENVS_DIR=\"\$(conda info --base)/envs\"}"
check() {   # environment, python code
  local environment_name=$1 python_code=$2
  if "$CONDA_ENVS_DIR/$environment_name/bin/python" -c "$python_code"; then echo "ok      $environment_name"
  else echo "FAILED  $environment_name"; fi
}
check aciids_project 'import numpy, pandas, sklearn, lightgbm, xgboost, networkx, obonet, matplotlib, torch; print("  torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")'
check aciids_dgl 'import torch, dgl, numpy, h5py, openpyxl, matplotlib, obonet, networkx, pandas, sklearn; assert numpy.__version__.startswith("1."); g = dgl.graph(([0, 1], [1, 2])); print("  torch", torch.__version__, "dgl", dgl.__version__, "(CPU build) graph with", g.num_edges(), "edges")'
check aciids_hgcmlda 'import torch, numpy, sklearn; x = torch.ones(2).cuda() if torch.cuda.is_available() else torch.ones(2); print("  torch", torch.__version__, "tensor on", x.device)'
check aciids_garb 'import torch, xgboost, numpy, sklearn, networkx, optuna; print("  torch", torch.__version__, "xgboost", xgboost.__version__, "optuna", optuna.__version__)'
check aciids_vghb_features 'import tensorflow as tf; print("  tensorflow", tf.__version__, "GPUs", tf.config.list_physical_devices("GPU"))'
check aciids_vghb_classify 'import importlib.metadata, snapml, sklearn; print("  snapml", importlib.metadata.version("snapml"), "scikit-learn", sklearn.__version__)'
check aciids_ldascgb 'import sklearn, numpy, scipy; assert sklearn.__version__ == "1.3.0"; print("  scikit-learn", sklearn.__version__)'
