"""Deploy the Soil Intelligence Streamlit app cleanly to Hugging Face Spaces.

Uploads only the runtime code, configs, saved models (~415 MB), sample datasets,
and evaluation outputs — skipping the 14 GB raw `data/` archive, local virtual
environments, and backup directories.

Usage:
    # 1. Inspect exact file list and upload size without uploading:
    ./.mamba/env/bin/python scripts_ext/deploy_hf_space.py --dry-run

    # 2. Deploy to Hugging Face Spaces (creates the Space automatically if needed):
    HF_TOKEN="hf_..." ./.mamba/env/bin/python scripts_ext/deploy_hf_space.py \
        --space <your-hf-username>/soil-intelligence
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEPLOY_ASSETS = ROOT / "hf_space_deploy"

ALLOW_PATTERNS = [
    "app.py",
    "app/**",
    "pages_ext/**",
    "src_ext/**",
    "src/**",
    "config/**",
    "config_ext/**",
    "models_ext/**",
    "data_ext/sample/**",
    "data_ext/punjab_shc/**",
    "data_ext/harmonized/**",
    "data_ext/acquisition/**",
    "outputs/**",
    "results/**",
    "results_ext/**",
]

IGNORE_PATTERNS = [
    "**/__pycache__/**",
    "**/*.pyc",
    "**/.DS_Store",
    "**/.pytest_cache/**",
    "models_ext/_backup*/**",
    "data/**",
    ".mamba/**",
    "_backups_*/**",
]


def _collect_runtime_files() -> list[Path]:
    """Collect verified runtime files matching ALLOW_PATTERNS and skipping backups/cache."""
    candidates: set[Path] = set()
    roots = [
        ROOT / "app.py",
        ROOT / "app",
        ROOT / "pages_ext",
        ROOT / "src_ext",
        ROOT / "src",
        ROOT / "config",
        ROOT / "config_ext",
        ROOT / "models_ext",
        ROOT / "data_ext" / "sample",
        ROOT / "data_ext" / "punjab_shc",
        ROOT / "data_ext" / "harmonized",
        ROOT / "data_ext" / "acquisition",
        ROOT / "outputs",
        ROOT / "results",
        ROOT / "results_ext",
    ]
    for item in roots:
        if not item.exists():
            continue
        if item.is_file():
            candidates.add(item)
            continue
        for f in item.rglob("*"):
            if not f.is_file():
                continue
            rel = f.relative_to(ROOT).as_posix()
            if "__pycache__/" in rel or rel.endswith(".pyc") or rel.endswith(".DS_Store"):
                continue
            if rel.startswith("models_ext/_backup"):
                continue
            candidates.add(f)
    return sorted(candidates)


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy Soil Intelligence to Hugging Face Spaces")
    parser.add_argument("--space", help="Target Hugging Face Space ID, e.g. username/soil-intelligence")
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN", ""), help="Hugging Face Write access token")
    parser.add_argument("--private", action="store_true", help="Create Space as private instead of public")
    parser.add_argument("--dry-run", action="store_true", help="List bundle files and total size without uploading")
    args = parser.parse_args()

    files = _collect_runtime_files()
    total_bytes = sum(f.stat().st_size for f in files)
    space_readme = DEPLOY_ASSETS / "README.md"
    space_reqs = DEPLOY_ASSETS / "requirements.txt"
    space_docker = DEPLOY_ASSETS / "Dockerfile"
    total_bytes += space_readme.stat().st_size + space_reqs.stat().st_size + space_docker.stat().st_size

    print(f"Verified runtime files: {len(files) + 3} files | Total bundle size: {total_bytes / (1024 * 1024):.2f} MB")
    largest = sorted(files, key=lambda p: p.stat().st_size, reverse=True)[:6]
    print("Largest artifacts in upload bundle:")
    for lf in largest:
        print(f"  - {lf.relative_to(ROOT)} ({lf.stat().st_size / (1024 * 1024):.2f} MB)")

    if args.dry_run:
        print("Dry-run complete. Re-run with --space <username>/soil-intelligence and HF_TOKEN=<token> to publish.")
        return

    if not args.space or "/" not in args.space:
        raise SystemExit("Error: pass --space <hf_username>/<space_name> (e.g., ankursharma/soil-intelligence)")

    try:
        from huggingface_hub import CommitOperationAdd, HfApi
    except ImportError as exc:
        raise SystemExit(
            "huggingface_hub is not installed. Run:\n"
            "  ./.mamba/env/bin/python -m pip install -U huggingface_hub"
        ) from exc

    token = args.token.strip() or None
    api = HfApi(token=token)
    who = api.whoami()
    print(f"Authenticated as Hugging Face user: {who.get('name', 'unknown')}")

    repo_url = api.create_repo(
        repo_id=args.space,
        repo_type="space",
        space_sdk="docker",
        private=args.private,
        exist_ok=True,
    )
    print(f"Space ready: {repo_url}")

    print(f"Uploading {len(files)} runtime files (~{total_bytes / (1024 * 1024):.1f} MB, large files use native LFS)...")
    api.upload_folder(
        folder_path=str(ROOT),
        repo_id=args.space,
        repo_type="space",
        allow_patterns=ALLOW_PATTERNS,
        ignore_patterns=IGNORE_PATTERNS,
        commit_message="Upload Soil Intelligence runtime app, models, and sample data",
    )

    # Atomically upload Space Dockerfile, README.md (Docker SDK + port 7860), and requirements.txt last
    api.create_commit(
        repo_id=args.space,
        repo_type="space",
        operations=[
            CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(space_readme)),
            CommitOperationAdd(path_in_repo="requirements.txt", path_or_fileobj=str(space_reqs)),
            CommitOperationAdd(path_in_repo="Dockerfile", path_or_fileobj=str(space_docker)),
        ],
        commit_message="Configure Hugging Face Docker Space for Streamlit (port 7860)",
    )

    print(f"\nDeployment upload finished! Live Space URL:\n  https://huggingface.co/spaces/{args.space}")


if __name__ == "__main__":
    main()
