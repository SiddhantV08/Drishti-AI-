# DR grader v2 - training run

What changed from v1 and why is in the docstring of `train_v2.py`. In short:
APTOS + DDR train for training, DDR valid for fitting the operating point,
DDR test / IDRiD / Messidor-2 locked as tests, EfficientNet-B3 at 512 px, and
five folds averaged into one ONNX graph.

`train_v2.ipynb` is generated from `train_v2.py`. Edit the script, then
regenerate the notebook; never edit the notebook by hand.

## Data roles

| Role | Images | Used for |
|---|---|---|
| train | APTOS 3,662 + DDR train 6,260 | 5-fold training; out-of-fold scores are diagnostics only |
| tune | DDR valid 2,503 | fitting cut points and calibration on the shipped ensemble |
| test | DDR test 3,759 | locked - read only after the operating point is fixed |
| external | IDRiD 516, Messidor-2 | never on Kaggle; graded locally through the product path |

DDR grade 5 ("poor quality") is excluded from grading.

## Run it on Kaggle

1. kaggle.com -> **Create -> New Notebook**.
2. **File -> Import Notebook** -> upload `train_v2.ipynb`.
3. Right panel -> **Add Input**:
   - search `APTOS 2019 Blindness Detection` -> add the competition
   - search `ddr-dataset-credits-to-authors` -> add the dataset by samriddhibagchi
4. Right panel -> **Session options**:
   - Accelerator: **GPU T4 x2** (not P100 - Kaggle's PyTorch does not run on it)
   - Internet: **On** (pretrained weights download at start)
5. Top right -> **Save Version** -> **Save & Run All (Commit)** -> Save.
   Not the interactive Run All: a committed version keeps running with the
   browser closed and saves its output.
6. Open the running version's log after ~30 minutes. Each epoch prints a
   line like `fold 0 epoch 1/15 ... 240s  fold eta 56m`. That number decides
   whether the run fits in Kaggle's 12-hour limit.

## If it stops before finishing

Kaggle stops a version at 12 hours. Every finished fold is already saved as
`v2_fold{k}.pt`. Open a new version of the notebook, **Add Input -> Your
Work -> Notebook output** of the stopped version, and run again: those folds
are loaded instead of retrained.

## What comes back

From the finished version's **Output** tab, download everything into
`local-data/v2-run/`:

- `dr_effnetb3_ordinal_ens5.onnx` - the model (~210 MB; not committed)
- `oof_v2.csv`, `tune_predictions.csv`, `test_predictions.csv` - scores
- `run_meta.json` - config, counts, library versions, timings, ONNX parity
- `v2_fold*.pt` - fold weights, only needed for resuming

## Verified before the first Kaggle run

A miniature run (55 real APTOS + DDR images, 1 epoch, 2 folds) on a local
RTX 4060 exercised every stage: data discovery, grade-5 exclusion, cache,
training, OOF, ensemble scoring, ONNX export and resume. The ONNX graph
matched PyTorch to 5e-6, and `preprocess` was byte-identical to
`backend/app/services/classifier.preprocess` on PNG and JPEG inputs.
