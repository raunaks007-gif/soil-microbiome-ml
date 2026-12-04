"""Upload the two >100 MB spectroscopy bundles to a FREE Hugging Face Model repo.

GitHub rejects files >100 MB (`visnir_models.joblib` = 181 MB, `mir_models.joblib` = 144 MB),
while Hugging Face Model repositories (`repo_type="model"`) are 100% free and public.
Once uploaded, Streamlit Community Cloud downloads them automatically on first use.

Usage:
    HF_TOKEN="hf_..." ./.mamba/env/bin/python scripts_ext/upload_large_models_hf.py \
        --repo ankur0078/soil-intelligence-models
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_EXT = ROOT / "models_ext"
LARGE_MODELS = ["visnir_models.joblib", "mir_models.joblib"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload >100 MB spectroscopy models to Hugging Face Hub")
    parser.add_argument(
        "--repo",
        default=os.environ.get("SOIL_HF_MODEL_REPO", "ankur0078/soil-intelligence-models"),
        help="Target HF Model repo ID (default: ankur0078/soil-intelligence-models)",
    )
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN", ""), help="Hugging Face Write token")
    args = parser.parse_args()

    from huggingface_hub import CommitOperationAdd, HfApi

    missing = [name for name in LARGE_MODELS if not (MODELS_EXT / name).is_file()]
    if missing:
        raise SystemExit(f"Missing model files in {MODELS_EXT}: {missing}")

    token = args.token.strip() or None
    api = HfApi(token=token)
    who = api.whoami()
    print(f"Authenticated as Hugging Face user: {who.get('name', 'unknown')}")

    repo_url = api.create_repo(repo_id=args.repo, repo_type="model", exist_ok=True)
    print(f"Free Model repo ready: {repo_url}")

    operations = []
    for name in LARGE_MODELS:
        path = MODELS_EXT / name
        print(f"Queuing {name} ({path.stat().st_size / (1024 * 1024):.2f} MB)...")
        operations.append(CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(path)))

    api.create_commit(
        repo_id=args.repo,
        repo_type="model",
        operations=operations,
        commit_message="Upload Vis-NIR and MIR v2.0 model bundles for Soil Intelligence",
    )
    print(f"\nDone! Models publicly hosted at: https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
