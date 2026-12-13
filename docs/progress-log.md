# Progress log

Plain-language record of what was done, why, and what came out of it. Newest
at the bottom. Numbers here are copied from the records named beside them.

## 2026-12-13

### Phase 0 - a working base
- **Moved the repo** from OneDrive to `C:\dev\Drishti-AI`. *Why:* gigabytes of
  retina images would otherwise sync to OneDrive.
- **Fixed a Windows crash** (`backend/app/__init__.py`). *Why:* Windows 11 ships
  its own older `onnxruntime.dll`, and Python was loading it instead of the
  model library's own copy, so the app crashed on start.
- **Fixed the Kaggle download scripts.** *Why:* the newer Kaggle tool is
  missing a dependency and saves files in a different folder.
- **Checked the model on this machine:** predictions match the original
  training run to within 0.025 on a grade scale whose narrowest band is 0.77.
- **Re-ran the IDRiD check here:** every metric reproduced exactly
  (`experiments/validation/idrid.json`). All tests pass.

### Phase 1 - grading model v2 (training on Kaggle)
- **Designed v2** (`experiments/classification_v2/`): EfficientNet-B3 at 512 px,
  trained on APTOS + DDR, five folds averaged into one model.
  *Why:* v1 saw only 3,662 images from one source and generalised poorly.
- **Kept test sets locked:** DDR test, IDRiD and Messidor-2 are never trained
  or tuned on. The cut points are fitted on DDR's validation split only.
  *Why:* a test the model was tuned on isn't a test.
- **Proved the script on this laptop first** in a tiny run. *Why:* a crash in
  hour 8 on Kaggle would waste the whole run.
- **Kaggle run started 15:24** after a ~2 h queue and one restart.
- **Wrote the finishing scripts:** `fit_v2_operating_point.py` (cut points and
  calibration from DDR valid), `evaluate_v2_ddr_test.py` (locked test,
  fingerprinted against the fitted settings), `validate_messidor2.py`,
  `compare_models.py`. The app loads v2 automatically once its files exist.

### A finding: v1 fails on Messidor-2
- v1 on Messidor-2 (1,744 specialist-graded images): referable sensitivity
  **43.5%**, specificity 95.0%, AUC 0.822. It missed 12 of 75 severe eyes.
  (`experiments/validation/messidor2_v1.json`)
- *Why it matters:* v1's 95.5% on APTOS does not carry over to a European,
  specialist-graded set. This is the bar v2 has to clear.

### A mistake (mine)
- While extracting Messidor-2 I deleted the downloaded images by accident:
  on Windows `images` and `IMAGES` are the same folder. You re-downloaded it.
  Rule now: extract, verify, and only then delete, asking first.

### Contract change
- **Split exudates into hard and soft** (`backend/app/contract.py`). *Why:* they
  are different findings, and the lesion datasets label them separately.

### Phase 2 - lesion model (in progress)
- **Plan:** one U-Net, five outputs (microaneurysms, haemorrhages, hard and
  soft exudates, optic disc), trained on this laptop's GPU.
- **Working at 1,440 px, not 512.** *Why:* microaneurysms are ~17 px wide on
  the original photos and would shrink to ~2 px at 512.
- **DDR's lesion data download was too slow** (Kaggle throttled one-file-at-a-
  time requests). Paused it to let the rate limit clear; next attempt uses a
  single-archive copy of the same data.
- **Got DDR's lesion data another way:** a 640 MB single-archive copy on
  Kaggle, downloaded in 37 s. *Checked before use:* all 757 images and 3,028
  masks present, masks match image sizes, and every image that also exists in
  the big DDR copy is byte-identical. A third copy offered optic-disc masks that
  the official DDR release does not have; not used, because nothing says how
  they were made. (`scripts/fetch_ddr_lesions.py`)
- **Made training fit in memory.** Only ~4 GB RAM is free, and holding 437
  big images in RAM needs ~5 GB. The cache now stores each image as a file the
  OS reads on demand, and all five masks packed into one byte per pixel.
  *Verified:* packed masks are identical to the originals; tiles line up with
  their masks (exudate pixels are brighter than their surroundings, as they
  should be).
- **Ran the whole pipeline in miniature** (train -> pick thresholds -> score
  tests -> export) before the real run, so a bug at the end can't waste the
  hour-long run.
- **Real lesion training started** on the laptop GPU: 12,000 steps, about
  0.45 s each, so roughly 1.5-2 h.
- **App side ready** (switches on when the model exists):
  - `backend/app/services/lesions.py` runs the model, counts regions per
    lesion type, and saves a coloured mask image per type.
  - The lesion model reads the photo *as captured*, like the grader. *Why:* it
    was trained on un-enhanced photos; the enhanced image is for people.
  - The UI shows the photo with the masks laid over it, with a colour key and
    the "detector output, not a clinical count" label. Neovascularization is
    named as not detected, and why.
  - `backend/tests/test_lesions.py` checks the app reproduces the training
    code's output on a demo image. *Why:* a small preprocessing mismatch
    once moved v1's grades by more than a full grade without failing anything.

### Kaggle v2 run crashed (not our code)
- The run spent 25 min preparing 16,184 images, then failed on the first
  training step: `cuDNN error: CUDNN_STATUS_EXECUTION_FAILED_CUDART`.
- *Why it's not our logic:* the same code trained fine on this laptop. Kaggle
  now ships PyTorch built for CUDA 13 (`torch 2.11.0+cu130`) on T4 GPUs, and
  the failure is inside NVIDIA's GPU library.
- *What I'm doing:* a 5-minute diagnostic on the same Kaggle machine that
  tries each GPU setting separately (one GPU vs two, memory layout, cuDNN
  autotuning, mixed precision) to find which one breaks, instead of guessing
  and burning another 25-minute warm-up per try. Quota used so far: ~30 min of
  30 h.
