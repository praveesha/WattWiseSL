"""Create/update the Hugging Face Docker Space and sync the application files to it.

The Space deliberately does NOT receive models/catboost_model.cbm: at start-up src/predict.py downloads the model from the
Hugging Face model repo, pinned to a specific commit (WATTWISE_MODEL_REVISION, set as a Space variable).
No secrets are stored in the Space or the repository; authentication comes from your local login or HF_TOKEN.

Usage:
    python scripts/publish_space.py [--revision <model-commit-sha>] [--dry-run]
If --revision is omitted, the current head commit of the model repo is pinned.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from huggingface_hub import CommitOperationAdd, HfApi

ROOT = Path(__file__).resolve().parent.parent

FILES = [
    "app.py", "Dockerfile", ".dockerignore", "requirements-app.txt", ".streamlit/config.toml",
    "src/__init__.py", "src/features.py", "src/explain.py", "src/predict.py",
    "models/best_params.json", "models/feature_schema.json",
    "reports/data_inspection.json", "reports/evaluation.json", "reports/shap_summary.json",
    "reports/figures/actual_vs_predicted.png", "reports/figures/residual_analysis.png", "reports/figures/shap_summary.png",
]

SPACE_README = """---
title: WattWise SL
emoji: ⚡
colorFrom: blue
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
license: cc-by-4.0
short_description: Explainable household electricity forecasting (Sri Lanka)
---

# WattWise SL

Explainable household electricity consumption forecasting. Enter your last three monthly readings (kWh) and get an estimate
for next month with a SHAP-based explanation.

- Model: [{model_repo}](https://huggingface.co/{model_repo}) (pinned to commit `{revision}`)
- Data: [{dataset_repo}](https://huggingface.co/datasets/{dataset_repo}) (LIRNEasia, CC BY 4.0)
- Source code: https://github.com/{username}/WattWiseSL

**Estimates only, not an electricity bill.** Trained on non-smart-meter households (understood to be LECO service areas);
not nationally representative. The model is about as accurate as repeating last month's value.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", help="model repo commit SHA to pin (default: current head)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    hf = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text())["huggingface"]
    user = hf["username"]
    space_id, model_repo, dataset_repo = f"{user}/{hf['space_repo']}", f"{user}/{hf['model_repo']}", f"{user}/{hf['dataset_repo']}"
    missing = [f for f in FILES if not (ROOT / f).exists()]
    if missing:
        raise SystemExit(f"Missing files: {missing}")
    if (ROOT / "models" / "catboost_model.cbm").as_posix() in [(ROOT / f).as_posix() for f in FILES]:
        raise SystemExit("The Space must not bundle the model file.")

    api = HfApi()
    revision = args.revision or api.model_info(model_repo).sha
    readme = SPACE_README.format(model_repo=model_repo, dataset_repo=dataset_repo, username=user, revision=revision)
    operations = [CommitOperationAdd(f, str(ROOT / f)) for f in FILES] + [CommitOperationAdd("README.md", readme.encode())]
    if args.dry_run:
        print(readme, "\nWould upload:", [o.path_in_repo for o in operations], f"-> {space_id}  (model pinned to {revision})")
        return

    api.create_repo(space_id, repo_type="space", space_sdk="docker", exist_ok=True)
    api.add_space_variable(space_id, "WATTWISE_MODEL_REPO", model_repo)
    api.add_space_variable(space_id, "WATTWISE_MODEL_REVISION", revision)
    info = api.create_commit(space_id, repo_type="space", operations=operations, commit_message="Sync WattWise SL application files")
    print(f"Space: https://huggingface.co/spaces/{space_id}\nLive URL: https://{user}-{hf['space_repo']}.hf.space\nSpace commit: {info.oid}")


if __name__ == "__main__":
    main()
