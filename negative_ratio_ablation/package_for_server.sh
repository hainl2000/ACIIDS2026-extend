#!/bin/bash
# One archive with everything the server needs besides the git checkout (run on this Mac from any folder):
#   negative_ratio_ablation/external/            old repo runners + the authors' code + LDAGM archive (prepare_external_code.py)
#   data/paper_datasets/<4 leaf splits>/          the published datasets (not committed)
#   cache/published_baselines/{hgcmlda,vghb,garb}_code/   the published baselines' code, extracted at the pinned commits
# The archive is stored in the repository with Git LFS (.gitattributes): commit and push it after rebuilding.
# On the server, after git lfs pull, extract it at the repository root:  tar -xzf aciids_negative_ratio_ablation_server.tar.gz
set -euo pipefail
repository_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repository_root"
archive_path="${1:-$repository_root/aciids_negative_ratio_ablation_server.tar.gz}"
python3 negative_ratio_ablation/prepare_external_code.py
paper_splits=(lncrnadisease_benchmark_leaf mndr_benchmark_leaf hgcmlda_dataset1_leaf hgcmlda_dataset2_leaf)
included_paths=(negative_ratio_ablation/external)
for split_name in "${paper_splits[@]}"; do included_paths+=("data/paper_datasets/$split_name"); done
for method_name in hgcmlda vghb garb; do included_paths+=("cache/published_baselines/${method_name}_code"); done
for included_path in "${included_paths[@]}"; do
  [ -e "$included_path" ] || { echo "missing: $included_path" >&2; exit 1; }
done
tar --exclude="__pycache__" --exclude=".DS_Store" -czf "$archive_path" "${included_paths[@]}"
echo "wrote $archive_path ($(du -h "$archive_path" | cut -f1)); copy it to the server and extract it at the repository root"
