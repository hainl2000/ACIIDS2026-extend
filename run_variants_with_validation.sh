#!/bin/zsh
# The variants given as arguments (linear score encoding) on every split, seed 0: one job per (split, fold), 8 in
# parallel with one thread each. Per job: the test run of every variant, then its validation AUC (hold-out of
# run_cross_validation.build_validation_holdout). Then the summaries. Run detached:
#   nohup caffeinate -i zsh run_variants_with_validation.sh <variant tag> ... > logs/<name>.log 2>&1 &
cd "$(dirname $0)"
PYTHON=/opt/homebrew/anaconda3/envs/conda_improved_aciids/bin/python
export OMP_NUM_THREADS=1
variant_tags="$*"
mkdir -p logs/cross_fitted_ldagm
for split_name in dataset2_v2026 dataset1_v2026_leaf dataset2_v2026_leaf; do
  for fold_number in 1 2 3 4 5; do echo "$split_name $fold_number"; done
done | xargs -P 8 -n 2 sh -c "(for variant_tag in $variant_tags; do \
$PYTHON run_cross_validation.py \$variant_tag \"\$0\" 0 \"\$1\"; \
$PYTHON run_cross_validation.py validation \$variant_tag \"\$0\" 0 \"\$1\"; done) \
> \"logs/cross_fitted_ldagm/run_with_validation_\$0_fold\$1.log\" 2>&1"
for split_name in dataset2_v2026 dataset1_v2026_leaf dataset2_v2026_leaf; do
  $PYTHON -c "
import config, run_cross_validation
split_summary = run_cross_validation.build_split_summary(list(config.VARIANTS_BY_TAG), '$split_name', 0)
split_summary.to_csv('logs/cross_fitted_ldagm/summary_$split_name.csv', index=False)"
done
echo done
