"""Upload a model folder to Hugging Face Hub."""

import os
import sys
from huggingface_hub import create_repo, upload_folder

HF_TOKEN = os.getenv("HF_TOKEN")
HF_USERNAME = os.getenv("HF_USERNAME")

# SCRIPT


def upload_model(model_name: str, local_dir: str):
    """
    Upload a local model folder (weights + config) to Hugging Face Hub.

    Args:
        model_name (str): The name of the repo on Hugging Face (will be
        created if missing).
        local_dir (str): Local path where your model files are stored.
    """

    if HF_TOKEN is None:
        raise ValueError(
            "❌ No HF_TOKEN found. Please set it as an environment variable."
        )

    repo_id = f"{HF_USERNAME}/{model_name}"
    # Create repo on the Hub (if it doesn't exist already)
    create_repo(repo_id, repo_type="model", exist_ok=True, token=HF_TOKEN)
    print(f"📂 Repo ready: {repo_id}")

    # Upload the entire local folder to the repo
    upload_folder(
        repo_id=repo_id,
        folder_path=local_dir,
        path_in_repo=".",  # Upload at repo root
        token=HF_TOKEN,
    )

    print(f"✅ Successfully uploaded to: https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    # Usage: python scripts/upload_model.py classifier
    if len(sys.argv) != 2:
        print("Usage: python scripts/upload_model.py [classifier|captionner]")
        sys.exit(1)

    model_type = sys.argv[1]

    if model_type == "classifier":
        upload_model("pokemon-type-classifier", "models/classifier")
    elif model_type == "captionner":
        upload_model("pokemon-image-captionner", "models/captionner")
    else:
        print("❌ Unknown model type. Use 'classifier' or 'captionner'.")
        sys.exit(1)
