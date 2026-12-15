"""Assemble the Hugging Face Space for the public demo.

Writes `local-data/space-build/`: the backend, the cards and records it reads,
the UI built in demo mode, the sample photographs, and a Dockerfile that
fetches the weights from the GitHub release and checks their hashes.

    python scripts/build_space.py            # assemble only
    python scripts/build_space.py --upload   # and push to the Space

Needs `npm` for the UI build, and `hf auth login` for --upload.
"""

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "local-data" / "space-build"
SAMPLES = ROOT / "local-data" / "space-samples"
SPACE = "Hyper-21/drishti-ai"
#: The weights the demo runs: grader v2, lesions, vessels, optic disc.
WEIGHTS = ["dr_effnetb3_ordinal_ens4.onnx", "lesions_unet_b3.onnx",
           "vessels_unet_b3.onnx", "optic_disc_unet_b0.onnx"]
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pt", "local-data")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    if not (SAMPLES / "index.json").exists():
        sys.exit(f"missing {SAMPLES}/index.json")
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    shutil.copytree(ROOT / "backend" / "app", OUT / "backend" / "app", ignore=SKIP)
    shutil.copy(ROOT / "backend" / "requirements.txt", OUT / "backend")
    shutil.copytree(ROOT / "experiments", OUT / "experiments", ignore=SKIP)
    shutil.copytree(ROOT / "rag_knowledge_base", OUT / "rag_knowledge_base", ignore=SKIP)
    (OUT / "scripts").mkdir()
    shutil.copy(ROOT / "scripts" / "build_rag_library.py", OUT / "scripts")
    (OUT / "matlab" / "models").mkdir(parents=True)
    shutil.copy(ROOT / "matlab" / "models" / "model_card.json", OUT / "matlab" / "models")
    shutil.copytree(SAMPLES, OUT / "samples")

    deploy = OUT / "deploy" / "space"
    deploy.mkdir(parents=True)
    models = ROOT / "matlab" / "models"
    (deploy / "weights.sha256").write_text(
        "".join(f"{sha256(models / w)} {w}\n" for w in WEIGHTS), newline="\n")
    shutil.copy(ROOT / "deploy" / "space" / "Dockerfile", OUT / "Dockerfile")
    shutil.copy(ROOT / "deploy" / "space" / "README.md", OUT / "README.md")

    # Same origin in the Space, so the API base is empty: requests go to /...
    env = {**os.environ, "VITE_API_BASE": "", "VITE_DEMO": "1"}
    npm = "npm.cmd" if sys.platform == "win32" else "npm"
    subprocess.run([npm, "run", "build"], cwd=ROOT / "frontend", env=env, check=True)
    shutil.copytree(ROOT / "frontend" / "dist", OUT / "frontend-dist")
    print(f"assembled {OUT}")

    if "--upload" in sys.argv:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(SPACE, repo_type="space", space_sdk="docker", exist_ok=True)
        api.upload_folder(folder_path=str(OUT), repo_id=SPACE, repo_type="space",
                          commit_message="Deploy Drishti-AI demo", delete_patterns=["*"])
        print(f"uploaded: https://huggingface.co/spaces/{SPACE}")


if __name__ == "__main__":
    main()
