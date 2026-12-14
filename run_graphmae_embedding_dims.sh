#!/bin/zsh
# GraphMAE encoder output size 256, 128, 64, 32 (Variant.node_embedding_dim), 5 scores, branches summed (width 50) or
# concatenated (50 + 50, width 100), on the splits given as arguments, seed 0. One job per (split, fold, size), the
# 256 jobs first (the slowest), 8 in parallel with one thread each; a job trains the GraphMAE of every graph of the fold
# at that size (cached in cache/node_embeddings/), then runs both variants on test and on the validation hold-out.
# Then the summaries. Run detached:
#   nohup caffeinate -i zsh run_graphmae_embedding_dims.sh <split name> ... > logs/run_graphmae_embedding_dims.log 2>&1 &
cd "$(dirname $0)"
PYTHON=/opt/homebrew/anaconda3/envs/conda_improved_aciids/bin/python
export OMP_NUM_THREADS=1
mkdir -p logs/cross_fitted_ldagm
for embedding_dim in 256 128 64 32; do
  for split_name in "$@"; do
    for fold_number in 1 2 3 4 5; do echo "$split_name $fold_number $embedding_dim"; done
  done
done | xargs -P 8 -n 3 sh -c "if [ \$2 = 128 ]; then dim_suffix=''; else dim_suffix=_node_embedding_dim_\$2; fi; \
(for variant_tag in five_features_with_graphmae_embeddings\$dim_suffix \
five_features_with_graphmae_embeddings_concatenated_hidden_dim_100\$dim_suffix; do \
$PYTHON run_cross_validation.py \$variant_tag \"\$0\" 0 \"\$1\"; \
$PYTHON run_cross_validation.py validation \$variant_tag \"\$0\" 0 \"\$1\"; done) \
> \"logs/cross_fitted_ldagm/run_graphmae_embedding_dim\$2_\$0_fold\$1.log\" 2>&1"
for split_name in "$@"; do
  $PYTHON -c "
import config, run_cross_validation
split_summary = run_cross_validation.build_split_summary(list(config.VARIANTS_BY_TAG), '$split_name', 0)
split_summary.to_csv('logs/cross_fitted_ldagm/summary_$split_name.csv', index=False)"
done
echo done
