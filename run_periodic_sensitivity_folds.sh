#!/bin/zsh
# run_periodic_sensitivity.py on every split and fold for one base variant (argument 1, a linear-encoding variant with
# node embeddings), seed 0: one job per (split, fold), 8 in parallel with one thread each. Then the summary. Run detached:
#   nohup caffeinate -i zsh run_periodic_sensitivity_folds.sh <base variant tag> > logs/run_periodic_sensitivity.log 2>&1 &
cd "$(dirname $0)"
PYTHON=/opt/homebrew/anaconda3/envs/conda_improved_aciids/bin/python
export OMP_NUM_THREADS=1
base_variant_tag=$1
mkdir -p logs/cross_fitted_ldagm
for split_name in dataset2_v2026 dataset1_v2026_leaf dataset2_v2026_leaf; do
  for fold_number in 1 2 3 4 5; do echo "$split_name $fold_number"; done
done | xargs -P 8 -n 2 sh -c "$PYTHON run_periodic_sensitivity.py $base_variant_tag \"\$0\" 0 \"\$1\" \
> \"logs/cross_fitted_ldagm/run_periodic_sensitivity_${base_variant_tag}_\$0_fold\$1.log\" 2>&1"
$PYTHON run_periodic_sensitivity.py summary $base_variant_tag
echo done
