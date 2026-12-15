# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

The project rules (non-negotiable clinical constraints, stub policy, working
style) live in AGENTS.md and apply here in full:

@AGENTS.md

## Commands

The venv lives at the repo root. On Windows the interpreter is
`.venv/Scripts/python.exe`, not `.venv/bin/python`.

Windows notes:
- `backend/app/__init__.py` preloads onnxruntime's bundled DLL. Windows 11
  ships an older `onnxruntime.dll` in System32 that otherwise gets loaded and
  crashes the import. Don't remove it.
- The fetch scripts call `uvx`; `uv` is installed into the venv, so put
  `.venv/Scripts` on `PATH` before running them.
- `cv2.GaussianBlur` differs slightly between Apple Silicon and x86, so the
  preprocessing fingerprint in a validation record is machine-specific. The
  IDRiD record was regenerated on x86 (2026-12-13); every metric reproduced
  exactly, only the fingerprint moved. If it fails on another machine,
  re-run the validation there; don't loosen the tolerance.
- Training (PyTorch, CUDA) uses a separate `.venv-train`, kept out of the app
  environment.

v2 grader: `experiments/classification_v2/README.md`. The app uses v2 only
when both `matlab/models/dr_effnetb3_ordinal_ens5.onnx` and
`experiments/classification_v2/model_card.json` exist; otherwise v1.
Validation records are per model (`idrid.json` / `idrid_v2.json`, ...).

```bash
# setup
python -m venv .venv && .venv/bin/pip install -r backend/requirements.txt
cd frontend && npm install

# run (API on :8000, UI on :5173)
cd backend && PYTHONPATH=. ../.venv/bin/python -m uvicorn app.main:app --reload
cd frontend && npm run dev

# backend tests: all, one file, one test
cd backend && PYTHONPATH=. ../.venv/bin/python -m pytest tests/ -q
cd backend && PYTHONPATH=. ../.venv/bin/python -m pytest tests/test_pipeline.py -q
cd backend && PYTHONPATH=. ../.venv/bin/python -m pytest tests/test_pipeline.py -k <name> -q

# frontend
cd frontend && npm run lint      # oxlint
cd frontend && npm run build     # tsc -b && vite build (the type check)
```

Untracked artifacts that tests and the demo depend on:

```bash
gh release download models-v2 --dir matlab/models  # all ONNX weights
python scripts/fetch_demo_images.py                 # six APTOS demo captures
python scripts/fetch_calibration_images.py          # quality-gate fit set
```

Tests that need weights, fetched images or dataset labels **skip** rather than
fail when those are absent (`needs_weights`, `needs_labels`, `pending` markers).
A green run on a fresh checkout is not a run of the classifier — check the skip
count before claiming something is verified.

## Architecture

**The contract is the spine.** `backend/app/contract.py` (Pydantic) defines
`EyeResult`, `PatientResult` and the request/response shapes.
`frontend/src/api.ts` is a hand-written TypeScript mirror of it; a change to
the contract has to land in both. (MATLAB and Simulink were dropped for Python;
`matlab/models/` survives only as the folder the ONNX weights and cards live in.)

**Per-eye then per-patient.** `pipeline.analyze_eye` runs one image through
the services and always returns through `fusion.gate`, which strips any
prediction from an ungradable eye. `pipeline.run_screening` then calls
`fusion.fuse`, where the worse eye drives grade, referral and priority.

**Which image each stage sees matters.** Enhancement (CLAHE) output is used
for quality re-assessment and display — but the classifier, Grad-CAM and the
lesion network read the image *as captured*, because neither network saw
enhanced inputs and Grad-CAM must explain the prediction actually made. Don't
"simplify" this into one working image.

**Lesions.** `services/lesions.py` runs a U-Net (`matlab/models/lesions_unet_b3.onnx`,
thresholds in `experiments/lesions/lesion_card.json`) and returns nothing when
either is missing. It must preprocess exactly as `experiments/lesions/train_lesions.py`
does; `tests/test_lesions.py` checks that against a reference map recorded at
training time.

**Classifier falls back to a stub.** `services/classifier.py` loads
`matlab/models/dr_effnetb0_ordinal.onnx` plus `model_card.json`; if either is
missing it reports `stub-v0` as model and threshold version. Grade cut points
come from `model_card.json`, never hardcoded. The model is EfficientNet-B0 with
an ordinal regression head (one continuous score, four cut points); preprocessing
must use OpenCV exactly as training did — a PIL reimplementation shifted outputs
by more than a grade boundary (see `requirements.txt` comments).

**Calibration.** `referral_probability` is Platt-scaled from the raw ordinal
score and is the only true probability in the result; `probabilities` is a
display distribution derived from that one scalar. Calibration constants come
from `experiments/calibration/calibration.json` via `scripts/fit_calibration.py`.

**Grad-CAM without gradients.** `services/explain.py` promotes the last feature
map to a graph output on an in-memory copy of the ONNX model and uses the linear
head's weights, so it needs the `onnx` package, not a training framework.

**Persistence.** SQLite via `backend/app/db.py`; the schema is created at import
time of `main.py` (not in a startup hook) so `TestClient` sees it. Generated
images go to `local-data/assets/` and are served from `/assets/{filename}`.

**Frontend.** React 19 + Vite, no router: the tab and case id live in the URL
hash (`src/lib/route.ts`: `#/screen`, `#/queue/<id>`, `#/sim`). API base is
`VITE_API_BASE`, defaulting to `http://localhost:8000`; backend CORS only allows
`localhost:5173`. One component per file with its CSS beside it; design tokens
in `src/styles/tokens.css`.

**Experiments are evidence, not code paths.** `scripts/` produce the records in
`experiments/` (validation on IDRiD, calibration, failures by severity,
ablation). Every metric in the README and on slides is read from those files or
`matlab/models/model_card.json`. APTOS cross-validation and IDRiD external
results are always reported separately, never merged.

## Git

Branch per task (`frontend/...`, `backend/...`, `ai/...`, `docs/...`), PR into
`main`, squash merge. Commit messages are `<Action> <what changed>`.
