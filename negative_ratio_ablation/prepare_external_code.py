"""Copy what the old repo's baselines need into negative_ratio_ablation/external/ (on this Mac, standard library only).

    python3 negative_ratio_ablation/prepare_external_code.py [--old-repo-dir ../ACIIDS2026]
      -> negative_ratio_ablation/external/old_repo/            data.py, config.py, LDAGM.py, data_preprocessing.ipynb,
                                                               experiments/<the runners>, cache/<the authors' code as
                                                               the runners extracted it>, our_dataset/<split> links
         negative_ratio_ablation/external/ACIIDS2026_archive_20261111/   the original LDAGM's archived inputs of
                                                               dataset1_v2026_leaf and its GCN auto-encoder notebook

external/ is not committed as files: it holds the authors' code (none of the nine repositories has a license) and
data. package_for_server.sh puts it, with the paper datasets and the published baselines' extracted code, into one
archive for the server, aciids_negative_ratio_ablation_server.tar.gz, stored in the repository with Git LFS. The layout keeps the paths the old runners compute from their own
folder (ROOT = external/old_repo, ROOT/../ACIIDS2026_archive_20261111), and our_dataset/<split> links to this
repository's data/ (the old repo's copies of the two leaf splits are the same files), so no runner is edited.
"""
import argparse
import os
import shutil

ABLATION_DIR = os.path.dirname(os.path.abspath(__file__))
REPOSITORY_ROOT = os.path.dirname(ABLATION_DIR)
EXTERNAL_DIR = os.path.join(ABLATION_DIR, "external")
OLD_REPO_FILE_PATHS = ("data.py", "config.py", "LDAGM.py", "data_preprocessing.ipynb",
                       "experiments/run_hgcgan.py", "experiments/run_mmhgan.py", "experiments/run_ldascgb.py",
                       "experiments/run_glalda.py", "experiments/glalda_published.py",
                       "experiments/run_ldagm_original.py", "experiments/build_ldagm_original_inputs.py")
OLD_REPO_CACHE_ENTRIES = ("hgcgan_orig", "mmhgan_orig", "mmhgan_cells", "ldascgb_code", "glalda_orig",
                          "doid_v2026-10-29.obo")
OLD_REPO_CACHE_PREFIXES = ("mmhgan_code", "glalda_sized_")       # per-split copies with the size literals replaced
ARCHIVE_ENTRIES = ("obtain_nonlinear_features.ipynb", "our_dataset/dataset1_v2026_leaf/A",
                   "our_dataset/dataset1_v2026_leaf/A_encoder")
SPLIT_DATA_DIRS = {"dataset1_v2026_leaf": "data/our_dataset", "dataset2_v2026_leaf": "data/our_dataset",
                   "lncrnadisease_benchmark_leaf": "data/paper_datasets", "mndr_benchmark_leaf": "data/paper_datasets",
                   "hgcmlda_dataset1_leaf": "data/paper_datasets", "hgcmlda_dataset2_leaf": "data/paper_datasets"}
IGNORED_NAMES = shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store", ".git")


def copy_entry(source_path, destination_path):
    os.makedirs(os.path.dirname(destination_path), exist_ok=True)
    if os.path.isdir(source_path):
        shutil.copytree(source_path, destination_path, ignore=IGNORED_NAMES, dirs_exist_ok=True)
    else:
        shutil.copy2(source_path, destination_path)


def prepare_external_code(old_repo_dir):
    old_repo_dir = os.path.abspath(old_repo_dir)
    archive_dir = os.path.join(os.path.dirname(old_repo_dir), "ACIIDS2026_archive_20261111")
    external_old_repo_dir = os.path.join(EXTERNAL_DIR, "old_repo")
    for file_path in OLD_REPO_FILE_PATHS:
        copy_entry(os.path.join(old_repo_dir, file_path), os.path.join(external_old_repo_dir, file_path))
    cache_entries = list(OLD_REPO_CACHE_ENTRIES) + sorted(
        entry for entry in os.listdir(os.path.join(old_repo_dir, "cache"))
        if entry.startswith(OLD_REPO_CACHE_PREFIXES) and os.path.isdir(os.path.join(old_repo_dir, "cache", entry)))
    for cache_entry in cache_entries:
        copy_entry(os.path.join(old_repo_dir, "cache", cache_entry),
                   os.path.join(external_old_repo_dir, "cache", cache_entry))
    for archive_entry in ARCHIVE_ENTRIES:
        copy_entry(os.path.join(archive_dir, archive_entry),
                   os.path.join(EXTERNAL_DIR, "ACIIDS2026_archive_20261111", archive_entry))
    our_dataset_dir = os.path.join(external_old_repo_dir, "our_dataset")
    os.makedirs(our_dataset_dir, exist_ok=True)
    for split_name, data_dir in SPLIT_DATA_DIRS.items():
        link_path = os.path.join(our_dataset_dir, split_name)
        if os.path.lexists(link_path):
            os.remove(link_path)
        os.symlink(os.path.relpath(os.path.join(REPOSITORY_ROOT, data_dir, split_name), our_dataset_dir), link_path)
    print(f"external code and data in {EXTERNAL_DIR}: {len(OLD_REPO_FILE_PATHS)} old-repo files, "
          f"{len(cache_entries)} cache entries, the LDAGM archive of dataset1_v2026_leaf, "
          f"{len(SPLIT_DATA_DIRS)} split links", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--old-repo-dir", default=os.path.join(REPOSITORY_ROOT, "..", "ACIIDS2026"))
    prepare_external_code(parser.parse_args().old_repo_dir)
