"""Upload trained model artifacts to Hugging Face Hub."""
import os
import sys
import traceback

from huggingface_hub import HfApi

REPO_NAME = "imdb-sentiment-nn"
FILES = [
    "model/model.pt",
    "model/vectorizer.pkl",
    "model/config.json",
    "model/metrics.json",
]


def main():
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "HF_TOKEN is empty or missing. "
            "Add secret 'HF_TOKEN' in GitHub: Settings -> Secrets and variables -> Actions."
        )

    api = HfApi()

    try:
        who = api.whoami(token=token)
        username = who["name"]
    except Exception as exc:
        raise RuntimeError(
            f"cannot authenticate with HF_TOKEN: {exc}. "
            "The token may be invalid; make sure you copied the full token (starts with 'hf_')."
        )

    print(f"Authenticated as Hugging Face user: {username}")
    repo_id = f"{username}/{REPO_NAME}"

    try:
        api.create_repo(repo_id, token=token, exist_ok=True, repo_type="model")
    except Exception as exc:
        raise RuntimeError(
            f"cannot create repo '{repo_id}': {exc}. "
            "The token may lack WRITE permission; recreate it with type 'Write'."
        )

    print(f"Repo ready: {repo_id}")

    for filename in FILES:
        if not os.path.exists(filename):
            raise RuntimeError(f"missing artifact '{filename}' (did train.py run?)")
        api.upload_file(
            path_or_fileobj=filename,
            path_in_repo=os.path.basename(filename),
            repo_id=repo_id,
            token=token,
            repo_type="model",
        )
        print(f"Uploaded {filename}")

    print(f"Model uploaded to https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        msg = traceback.format_exc()
        print(msg)
        with open("upload_error.txt", "w", encoding="utf-8") as f:
            f.write(msg)
        sys.exit(1)
