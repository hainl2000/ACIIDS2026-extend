"""Verbatim copies of the authors' code (git archive of a pinned commit of the local clones) under
cache/published_baselines/<method>_code/, and the helpers that run it with its file I/O redirected."""
import ast
import os
import shutil
import subprocess

PUBLISHED_CODE_DIR = os.environ.get("ACIIDS_PUBLISHED_CODE_DIR", "../../lncRNA-disease")
CODE_CACHE_DIR = "./cache/published_baselines"
REPOSITORY_BY_METHOD = {
    # github.com/aI-area/HGCMLDA tracks Module.py (the model); the ZZQ-UCAS/HGCMLDA clone at f25baac lacks it and its
    # other files are identical
    "hgcmlda": (f"{PUBLISHED_CODE_DIR}/HGCMLDA/HGCMLDA (module)/HGCMLDA", "d7acb68a22aab15e240d27d0a5a91cef144a22b8"),
    "vghb": (f"{PUBLISHED_CODE_DIR}/[2026]LDA-VGHB/LDA-VGHB", "df107e8a1fcd24a6ea19598f78818cd4aa46d904"),
    "garb": (f"{PUBLISHED_CODE_DIR}/[2025]LDA-LDAGARB-GraphAutoencoder-Noise-Robust-Gradient-Boosting",
             "b1b96d9224b79b2040b012d514f47984d74903fa"),
}


def extract_published_code(method_name):
    """Directory holding `git archive <pinned commit>` of the method's clone (extracted once; the data folders are
    left out). Fails when the clone's HEAD moved."""
    repository_dir, pinned_commit = REPOSITORY_BY_METHOD[method_name]
    code_dir = os.path.abspath(f"{CODE_CACHE_DIR}/{method_name}_code")
    commit_file_path = f"{code_dir}/COMMIT"
    if os.path.exists(commit_file_path):
        with open(commit_file_path) as commit_file:
            if commit_file.read().strip() == pinned_commit:
                return code_dir
    head_commit = subprocess.run(["git", "-C", repository_dir, "rev-parse", "HEAD"], capture_output=True, text=True,
                                 check=True).stdout.strip()
    assert head_commit == pinned_commit, f"{method_name} clone moved: HEAD {head_commit}"
    shutil.rmtree(code_dir, ignore_errors=True)
    os.makedirs(code_dir)
    tracked_files = subprocess.run(["git", "-C", repository_dir, "ls-files"], capture_output=True, text=True,
                                   check=True).stdout.split("\n")
    code_files = [path for path in tracked_files if path.endswith((".py", ".md"))]
    subprocess.run(["git", "-C", repository_dir, "archive", "-o", f"{code_dir}/code.tar", pinned_commit, *code_files],
                   check=True)
    subprocess.run(["tar", "-x", "-f", f"{code_dir}/code.tar", "-C", code_dir], check=True)
    os.remove(f"{code_dir}/code.tar")
    with open(commit_file_path, "w") as commit_file:
        commit_file.write(pinned_commit + "\n")
    return code_dir


def load_definitions_from_script(script_path, definition_names, namespace):
    """Execute only the top-level imports and the named function / class definitions of a script whose module level
    also runs an experiment (e.g. LDA-GARB's main.py), into namespace; returns namespace."""
    with open(script_path) as script_file:
        script_tree = ast.parse(script_file.read(), filename=script_path)
    kept_nodes = [node for node in script_tree.body
                  if isinstance(node, (ast.Import, ast.ImportFrom))
                  or (isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in definition_names)]
    found_names = {node.name for node in kept_nodes if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    assert found_names == set(definition_names), f"missing in {script_path}: {set(definition_names) - found_names}"
    exec(compile(ast.Module(body=kept_nodes, type_ignores=[]), script_path, "exec"), namespace)
    return namespace
