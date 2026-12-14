#!/bin/zsh
# Sum vs concatenation of the node-embedding and score branches (config.BRANCH_COMBINATIONS), 5 scores + masked-VGAE
# embeddings, every split, seed 0: one job per (split, fold), 8 in parallel with one thread each. Per job: the test run
# of the three new variants, then the validation AUC (hold-out of choose_periodic_encoding_settings) of all four.
# Then the summaries. Run detached:
#   nohup caffeinate -i zsh run_branch_combination_variants.sh > logs/run_branch_combination_variants.log 2>&1 &
cd "$(dirname $0)"
PYTHON=/opt/homebrew/anaconda3/envs/conda_improved_aciids/bin/python
export OMP_NUM_THREADS=1
mkdir -p logs/cross_fitted_ldagm
for split_name in dataset2_v2026 dataset1_v2026_leaf dataset2_v2026_leaf; do
  for fold_number in 1 2 3 4 5; do echo "$split_name $fold_number"; done
done | xargs -P 8 -n 2 sh -c "(for variant_tag in five_features_with_embeddings_hidden_dim_100 \
five_features_with_embeddings_concatenated_hidden_dim_50 five_features_with_embeddings_concatenated_hidden_dim_100; do \
$PYTHON run_cross_validation.py \$variant_tag \"\$0\" 0 \"\$1\"; done; \
for variant_tag in five_features_with_embeddings five_features_with_embeddings_hidden_dim_100 \
five_features_with_embeddings_concatenated_hidden_dim_50 five_features_with_embeddings_concatenated_hidden_dim_100; do \
$PYTHON run_cross_validation.py validation \$variant_tag \"\$0\" 0 \"\$1\"; done) \
> \"logs/cross_fitted_ldagm/run_branch_combination_\$0_fold\$1.log\" 2>&1"
for split_name in dataset2_v2026 dataset1_v2026_leaf dataset2_v2026_leaf; do
  $PYTHON -c "
import config, run_cross_validation
split_summary = run_cross_validation.build_split_summary(list(config.VARIANTS_BY_TAG), '$split_name', 0)
split_summary.to_csv('logs/cross_fitted_ldagm/summary_$split_name.csv', index=False)
print('$split_name'); print(split_summary.pivot(index='variant', columns='paper_label', values='auc_mean').round(4).to_string())"
done
echo done
