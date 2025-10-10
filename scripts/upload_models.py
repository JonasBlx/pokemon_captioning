"""Upload a model file or folder to Hugging Face Hub."""

import os
import sys
from dotenv import load_dotenv
from huggingface_hub import create_repo, upload_file, upload_folder

load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")
HF_USERNAME = os.getenv("HF_USERNAME")


def upload_model(model_name: str, local_path: str):
    """
    Upload either a single model file (.pth) or a folder to Hugging Face Hub.
    """

    if HF_TOKEN is None:
        raise ValueError(
            "❌ No HF_TOKEN found. Please set it as an environment variable."
        )
    if HF_USERNAME is None:
        raise ValueError(
            "❌ No HF_USERNAME found. Please set it as an environment variable."
        )

    repo_id = f"{HF_USERNAME}/{model_name}"
    create_repo(repo_id, repo_type="model", exist_ok=True, token=HF_TOKEN)
    print(f"📂 Repo ready: {repo_id}")

    if os.path.isdir(local_path):
        upload_folder(
            repo_id=repo_id,
            folder_path=local_path,
            path_in_repo=".",
            token=HF_TOKEN,
        )
    elif os.path.isfile(local_path):
        upload_file(
            repo_id=repo_id,
            path_or_fileobj=local_path,
            path_in_repo=os.path.basename(local_path),
            token=HF_TOKEN,
        )
    else:
        raise FileNotFoundError(f"❌ Path not found: {local_path}")

    print(f"✅ Successfully uploaded to: https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scripts/upload_models.py [classifier|captioner]")
        sys.exit(1)

    model_type = sys.argv[1]

    if model_type == "classifier":
        upload_model(
            "pokemon-type-classifier", "models/pokemon-type-classifier.pth"
        )
    elif model_type == "captioner":
        upload_model("pokemon-image-captioner", "models/pokemon-captioner.pth")
    else:
        print("❌ Unknown model type. Use 'classifier' or 'captioner'.")
        sys.exit(1)
