#!/usr/bin/env bash
# Assemble a deployable Space folder (app + the pure-python modules it needs) and push it to the Hub.
#
# Usage:   space/build_space.sh <hf-user>/<space-name>
# Needs:   a Hugging Face PRO account (free accounts get 402: only static Spaces are free),
#          HF_TOKEN with write access (to create the Space and upload to it).
# Optional:
#   SPACE_HF_TOKEN  a READ token stored as the Space's HF_TOKEN secret, so the Space can download a private model.
#                   Leave unset if the model repo is public.
#   MODEL_REPO      model to serve (default Srini410/telltale), stored as the TELLTALE_MODEL_REPO variable.
#   SPACE_PRIVATE=1 create the Space as private (default: public demo).
set -euo pipefail
SPACE_ID="${1:?usage: build_space.sh user/space}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/runs/space_build"
rm -rf "$OUT" && mkdir -p "$OUT/telltale"
cp "$ROOT/space/app.py" "$ROOT/space/requirements.txt" "$ROOT/space/README.md" "$OUT/"
cp "$ROOT/telltale/__init__.py" "$ROOT/telltale/text.py" "$ROOT/telltale/inference.py" "$OUT/telltale/"

SPACE_ID="$SPACE_ID" OUT="$OUT" python - <<'PY'
import os
from huggingface_hub import HfApi

api = HfApi(token=os.environ.get("HF_TOKEN") or None)
space = os.environ["SPACE_ID"]
api.create_repo(space, repo_type="space", space_sdk="gradio", exist_ok=True,
                private=os.environ.get("SPACE_PRIVATE") == "1")
model = os.environ.get("MODEL_REPO", "Srini410/telltale")
api.add_space_variable(space, "TELLTALE_MODEL_REPO", model)
read_token = os.environ.get("SPACE_HF_TOKEN")
if read_token:
    api.add_space_secret(space, "HF_TOKEN", read_token)
    print("stored SPACE_HF_TOKEN as the Space's HF_TOKEN secret")
elif api.model_info(model).private:
    print(f"WARNING: {model} is private and SPACE_HF_TOKEN is not set: the Space will fail to download it.")
api.upload_folder(repo_id=space, repo_type="space", folder_path=os.environ["OUT"],
                  commit_message="Deploy Telltale demo")
print(f"Deployed https://huggingface.co/spaces/{space} (first build takes a few minutes)")
PY
