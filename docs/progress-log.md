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
- **Found the cause:** on Kaggle's two-GPU machine, training with the
  "channels-last" memory layout crashes inside cuDNN, whether or not cuDNN's
  autotuner is on. Standard layout + autotuner off runs cleanly at 0.44 s per
  32-image step (~73 images/s). Neither setting changes what the model learns -
  only how the GPU arranges the work.
- **Fixed and restarted** (Kaggle version 5, pushed 16:11). Expected: ~25 min
  preparing images, then ~3 h for the five folds - well inside the 12 h limit.

### Lesion training - validation checks so far (DDR valid, pixel AUPR)
| Step | Microaneurysms | Haemorrhages | Hard exudates | Soft exudates |
|---|---|---|---|---|
| 1,000 | 0.000 | 0.338 | 0.210 | 0.335 |
| 2,000 | 0.049 | 0.443 | 0.461 | 0.394 |
| 3,000 | 0.295 | 0.595 | 0.595 | 0.526 |
| 4,000 | 0.318 | 0.569 | 0.572 | 0.516 |
| 5,000 | 0.334 | 0.567 | 0.620 | 0.494 |

### Phase 3 - vessel segmentation (prepared, waiting for the GPU)
- **Dataset: FIVES** (800 expert-annotated photos at 2048 px, 200 each of
  normal / diabetic retinopathy / glaucoma / AMD, licence CC BY 4.0). Copy
  verified: archive intact, all 800 image-mask pairs present.
- **Split fixed before training:** 538 train, 60 "select" (15 per disease
  group, fixed seed) for picking the checkpoint and threshold, and the official
  200 test images locked until the end.
- **Caught two data problems with a 4-image dry run** before any real training:
  - 11 masks are stored with a transparency layer, and my first reader
    mistook that layer for "vessel everywhere". *Fix:* read masks as
    greyscale. (My bug, not the data's.)
  - 2 training masks (`447_G`, `448_G`) are genuinely empty - every retina
    photo has vessels, so these labels are broken. *Fix:* left out of
    training, written down in the script. Test images are used as published.
- **Evaluation** (`experiments/vessels/evaluate_vessels.py`): Dice,
  sensitivity, specificity, accuracy and ROC AUC on the 200 test images at full
  2048 px, inside the retina only (counting the black border as "correctly not
  vessel" would inflate the scores), overall and per disease group.

### App wiring for anatomy (switches on when the models exist)
- Results now carry optional `vessel_url` and `optic_disc_url`. Older saved
  results still load.
- `backend/app/services/anatomy.py`: vessels from the FIVES model; optic disc
  from the lesion model's 5th output (its largest region - one eye, one disc).
- The evidence view stacks the photo, vessels, disc outline and lesion masks,
  each with an on/off checkbox (`EvidenceOverlay.tsx`).

### Housekeeping
- Disk fell to 11 GB free (image caches for training take ~11 GB). Deleted only
  my own redundant downloads after checking every file in them was already
  extracted at the right size: the FIVES zip, the DDR-lesion zip, and my
  abandoned file-by-file DDR download. 14 GB free now. Your files untouched.
- GPU jobs are chained so each starts the moment the last ends: lesion eval ->
  vessel training -> vessel eval (`local-data/chain.log`).
| 6,000 | 0.355 | 0.660 | 0.634 | **0.016** |
| 7,000 | 0.349 | 0.673 | 0.659 | **0.061** |

- **Soft exudates collapsed in run 1** while the others kept improving. Cause
  (my loss function): the Dice part was applied even to batches with no soft
  exudates in them, and on an empty target Dice rewards "predict nothing". A
  rare class is absent from most batches, so it was pushed to silence.
  *Fix:* Dice only for classes present in the batch (the standard remedy).
- **Plan that keeps the tests clean:** run 1 finishes as a baseline; vessels
  train next (GPU never idle); then lesion run 2 with the fix. The winner is
  picked on **validation** scores, and only the winner is scored on the locked
  test sets. Picking by test score would quietly turn the test into tuning.
| 8,000 | 0.350 | 0.674 | 0.670 | 0.109 |

### Stopped at ~17:05: PC ran critically low on memory
Claude Code stops background jobs when Windows runs out of RAM, and it did:
- **Lesion run 1** stopped at step 9,000 of 12,000. Its best checkpoint
  (step 5,000, validation average 0.504) was already saved and is intact in
  `local-data/lesion-run/lesions_best.pt`.
- **The GPU chain** (vessels, then lesion run 2) had not started anything.
- **The Kaggle watcher** stopped; the Kaggle run itself is unaffected.
- Nothing is restarted automatically after this kind of stop - it waits for
  you. Free RAM afterwards: 7.8 GB of 15.7.

**To resume** (in this conversation, just say "resume"): the order is
vessel training -> vessel eval -> lesion run 2 (with the loss fix) -> pick the
better lesion run on validation -> evaluate it on the locked tests -> wire both
into the app. Closing Edge and other apps first gives training more headroom.

## Dec 13, evening: resumed at 23:42

- **23:42 Vessel training started** on the laptop GPU (FIVES, 8,000 steps,
  ~50 min). First check at step 1,000: Dice 0.916 on the 60 held-out
  selection images. The reportable number comes later, from the 200 test
  images it never sees in training.
- **Kaggle v2** was found *running* at 23:38 (it had been queued since 16:12).
- **PDF report (Phase 5, done).** `GET /screening/{id}/report.pdf`, and a
  "Download report (PDF)" button on the case view. *Why it is built from the
  stored result and not re-run:* the PDF must say exactly what the screen said
  when the health worker acted on it, even after a model upgrade. It carries
  every guard the UI has: no grade on an ungradable eye, lesion counts labelled
  detector output, Grad-CAM labelled influence, neovascularization "not
  assessed", the disclaimer and model versions always printed. A probability
  under 1% prints as "below 1%", not "0%", since the calibration never claims
  certainty.
- **Deployment simulation (Phase 5, done).** The old module was one formula
  with a typed-in 22% referral rate. It is now a seeded stochastic simulation
  of a working year: random arrivals, capture stations, upload bandwidth, the
  quality gate sending people back, the AI flagging with its **measured**
  sensitivity/specificity (read from the Messidor-2 record), and specialists
  clearing a queue with variable review times. 20 runs per scenario give
  waiting times, backlogs, referrals and **missed referable cases per year**,
  each with its spread. A stress scenario (D) shows the bottleneck moving to
  the specialists. *What is assumed is printed as assumed:* 10% prevalence of
  referable DR, and all staffing, bandwidth and timing figures. With v1's
  measured 43.5% sensitivity the simulation misses ~5,650 referable patients a
  year in a 100k programme - the plainest statement of why v2 matters. It
  will update itself when a v2 Messidor-2 record exists.

## Dec 14, early morning

- **00:15-00:45 Clinical assistant (Phase 5, done).** Answers are sentences
  quoted word for word from open-access Indian guideline papers (AIOS/VRSI
  consensus 2021, operational guidelines 2020, national DR survey 2021; all
  CC BY-NC-SA 4.0, fetched by `scripts/build_rag_library.py`, not committed)
  and from model documentation generated from our own records. *Why no
  language model:* the Claude API costs per question, and a quoting assistant
  cannot invent medical advice. Off-topic questions get "no passage answers
  this". "Ask the guidelines" panel added to the case view.
- **Prevalence sourced:** the simulation now uses 5.1% (retinopathy beyond
  mild, national survey Table 4) instead of a 10% placeholder; the mapping from
  Scottish grades to grade 2+ is ours and labelled approximate.
- **~00:30 Local jobs stopped again for low memory.** Vessel training reached
  step 7,200 of 8,000; its best checkpoint (step 7,000, Dice 0.940 on held-out
  images) is saved. Vessel evaluation and lesion run 2 have not run.
- **Kaggle v2 died** at 2 h 12 min, in fold 2 of 5, with "Kernel died" and no
  Python error - the machine ran out of RAM. Cause: each fold's data workers
  stayed alive, each mapping the 12.7 GB image cache. Folds 0 and 1 had
  finished (held-out QWK 0.873 and 0.868) and were saved.
  *Fix:* workers no longer outlive an epoch, each fold is cleaned up before
  the next, and every epoch logs RAM. The two finished folds were uploaded as
  a **private** Kaggle dataset (`siddhantvooda/drishti-v2-folds`) so the
  re-run (version 6, pushed 09:2x) trains only folds 2-4.

## Dec 14, morning

- **09:21 Vessel model evaluated, and a real bug caught.** A safety test
  (the app must reproduce training's output on a demo photo) failed: 0.052
  vs 0.064. Cause, in my evaluation code: the helper that picks the threshold
  switched the model back into *training mode* afterwards, so the 200 test
  images were scored with BatchNorm in training mode - which also rewrote its
  statistics from the test images. The first figure (Dice 0.909) is void.
  *Fix:* the helpers restore the model's mode, and both evaluation scripts
  now assert evaluation mode before touching a test set. Lesion evaluation
  had the same helper and was fixed before it ever ran.
- **09:28 Vessel model, honest result.** FIVES official test (200 images,
  native 2048 px, inside the field of view): **Dice 0.928**, sensitivity
  0.915, specificity 0.994, ROC AUC 0.993. By group: AMD 0.940, DR 0.921,
  glaucoma 0.924, normal 0.925. Training was stopped at step 7,200 of 8,000
  (memory stop); the step-7,000 checkpoint was the best on the selection set.
  Safety test passes; the vessel layer is live in the app.
- **09:24 Lesion run 2** (with the soft-exudate fix) started on the GPU.
- **Kaggle v2** version 6 queued since ~09:20.
- **11:00-12:00 README rewritten (Phase 6).** Every figure sits in a block
  filled by `scripts/build_readme.py` from a measured record; the prose has no
  numbers, and a test fails if the README drifts from the records. MATLAB and
  Simulink plans removed from the docs (both replaced by Python).
- **12:31 Kaggle v2 started running** (queued since 09:20).
- **12:36-16:10 the laptop slept**, pausing lesion run 2 at step 9,200; it
  resumed on wake with nothing lost. Sleep-when-plugged-in is now "Never".
- **~14:47 Kaggle v2 died again, in fold 4** ("Kernel died"). The RAM readout
  added this morning showed why: host memory grows ~0.65 GB per epoch and is
  not returned between folds (5.7 GB at fold 2's start, 29.8/31 GB at the
  end), so a run fits about 2.5 folds. Folds 2 and 3 finished (OOF QWK with
  even cuts 0.834 and 0.859) and were added to the private dataset; version 9,
  started 16:16, trains only fold 4 (one fold fits easily) and then builds the
  five-fold ensemble.
- **Lesion run 2** is clearly better than run 1 on DDR validation: best mean
  AUPR 0.608 at step 10,000 against run 1's 0.504, and soft exudates hold
  (0.654) where run 1's collapsed.

## Dec 14, afternoon

- **16:34 lesion run 2 finished.** Chosen over run 1 on DDR validation alone
  (best mean lesion AUPR 0.616 at step 11,000 against 0.504). The selection
  never looked at a test image.
- **16:41 first locked-test score, then a data bug found.** IDRiD hard
  exudates scored 0.244 though nearly every test image scored 0.59-0.95 on its
  own. Cause: `IDRiD_81_EX.tif` is the one RGBA mask among IDRiD's 363, and
  the loader's max over all bands read its opaque alpha as "every pixel is
  exudate". Training and every DDR mask are single-band, so only the IDRiD
  test score was affected. Fixed (alpha dropped) and re-scored: hard
  exudates 0.846.
- **Lesion results (pixel AUPR, IDRiD test n=27 / DDR test n=225):**
  microaneurysms 0.406 / 0.156, haemorrhages 0.664 / 0.480, hard exudates
  0.846 / 0.535, soft exudates 0.553 / 0.411; optic disc 0.987 (IDRiD only).
- **ONNX export checked:** largest logit gap to PyTorch 0.39, but it sits in
  confident background; at most 1 pixel in ~1,000 positives changes side of a
  threshold.
- **Optic disc display fixed.** On a grey-cast APTOS demo photo the disc
  channel also fired over 43% of the retina and the app drew the biggest
  region. The channel learned from 54 IDRiD masks (one camera). The app now
  draws only a region shaped like a disc (size, fill and aspect bounds taken
  from all 81 IDRiD masks, widened), else nothing. Checked by eye on 40
  photos each from Messidor-2, APTOS and DDR: the outline is on the disc in
  nearly all, absent in about 18 of 120, wrong in 2-3. A brightness rule was
  measured and rejected: it did not separate the wrong picks. Stated as a
  limitation in the README.

## Dec 14, evening: grader v2 measured

- **17:46 Kaggle finished fold 4**; all five folds were trained over three
  runs (folds 0-1, 2-3, 4) because of the RAM leak. Out-of-fold QWK per fold
  (even cuts): 0.878, 0.870, 0.834, 0.859, 0.857.
- **Export checked here, not on Kaggle.** Kaggle's latest image lacks
  onnxruntime, so the run skipped its own parity check. The ONNX graph was
  run through the product's preprocessing on the 328 local DDR photos that
  have recorded Kaggle scores: 99% agree within 0.000005, worst 0.06.
- **Operating point fitted on DDR valid only:** cuts 0.268 / 0.744 / 2.696 /
  3.373; on DDR valid sensitivity 90.3%, specificity 96.5% (in-sample).
- **Locked DDR test (3,759): sensitivity 74.0%, specificity 95.6%, AUC
  0.938, QWK 0.805.** The gap to validation has a cause in the data, found
  after the test was scored: DDR names photos two ways, and in its
  validation split not one date-named photo is referable, while in the test
  split 34% are. The cut was therefore tuned on the other photo type only;
  on test, sensitivity is 91.6% on that type and 61.8% on date-named photos.
  The test result stands; the cut was not refitted after seeing it.
- **External, never seen in training or fitting:**
  IDRiD (516): sensitivity 83.9% -> 96.3%, specificity 87.6% -> 64.2%,
  AUC 0.932 -> 0.962. Messidor-2 (1,744): sensitivity 43.5% -> 98.5%,
  specificity 95.0% -> 40.2%, AUC 0.822 -> 0.938.
  Ranking (AUC) improved everywhere; the cut fitted on DDR does not carry
  over: v2 over-refers on both external sets, the mirror image of v1.
- Two scripts still had v1's 456 px hard-coded (the validators'
  preprocessing fingerprint, and four tests); both now follow the active
  model. Each validator crashed once at its last step before the fix.
- **Open decision for the owner:** where the referral cut should sit. See the
  summary given in the session; nothing was refitted.

## Dec 14, night: operating point revision 2 and the fold 2 failure

- **Owner's decision:** refit the referral cut on a pooled, multi-source
  selection set (option 2), reported as a post-hoc revision; target kept at
  90% sensitivity (95% would pull the pooled cut to 0.54 and refer more
  healthy patients on every source). Revision 1's card and records are kept
  in `experiments/validation/v2_first_fit/`.
- **Why the sources disagree:** the highest 90%-sensitive cut is 1.62 on APTOS,
  0.71 on DDR train and 0.77 on DDR valid. Grade 1 scores 1.63 on APTOS but
  0.5 on DDR. One cut cannot fit every source; the pooled one is a compromise.
  DDR's date-named photos are 0% referable in train *and* valid but 34% in
  test, so no allowed selection set can fix v2's DDR-test misses there.
- **Found a real model defect while refitting.** The first pooled Platt fit
  came out flat (slope 1.0, ECE 0.168). Cause: five of ~16,000 images scored
  33 to 3,360. Traced to fold 2's network alone: on DDR train 007-2309-100
  (grade 0, an ordinary photo that passes the quality gate) it outputs 4,223
  where the other four give 0.5-1.3; activations blow up from block 4 onward.
  Fold 2 was also the weakest member (OOF QWK 0.834).
- **Fix 1: ship four members.** `train_v2.py` now excludes fold 2, writes every
  member's score on DDR valid and test (`member_scores.csv`), and exports
  `dr_effnetb3_ordinal_ens4.onnx`. Kaggle version 10 re-scores with no
  training. Fold 2's out-of-fold rows are dropped from the selection set.
- **Fix 2: an app guard.** A score outside the card's fitted range gives the
  eye no grade and a "needs ophthalmologist grading" flag; such an eye can
  never let the patient be called non-referable. Three tests pin it.
- **Validators** now save every image's score locally and count out-of-range
  outputs.

### Decisions made while the owner slept (Dec 14-15)
- Kept the 90% sensitivity target (owner allowed 95% only if 90% was not okay).
- Dropped fold 2 from the ensemble rather than retraining it (faster, deterministic; fold 2 was also the weakest).
- Added the out-of-range guard as a "manual review" flag, not a recapture.

### Dec 15, 01:32-: four-member grader and revision 2 (done overnight)
- **01:32 Kaggle version 10 finished.** `member_scores.csv` confirms fold 2 is
  the only member that runs away (3 scores above 10 on DDR valid+test, max
  3,488); the other four stay between -0.8 and 6.4. The four-member ensemble's
  tune and test scores top out at 5.9.
- **ONNX parity, checked locally.** Kaggle's image has no onnxruntime, so the
  check ran here: 185 DDR test photos through the app's own preprocessing,
  max difference from Kaggle's recorded scores under 0.0001.
- **Swapped the run files.** The five-member scores moved to
  `local-data/v2-run-ens5/` (kept, not deleted); `local-data/v2-run/` now holds
  the four-member ones; `dr_effnetb3_ordinal_ens4.onnx` copied into
  `matlab/models/`.
- **Pooled refit (revision 2).** Selection set: 10,441 images (APTOS train and
  DDR train out-of-fold, fold 2 rows dropped, plus DDR valid). Cuts
  0.41 / 0.90 / 2.52 / 3.12; 90.7% sensitivity, 91.2% specificity in-sample;
  calibration error 0.032 cross-validated (was 0.168 with fold 2's outliers).
- **Locked DDR test (revision 2):** QWK 0.804, sensitivity 71.0%, specificity
  96.4%, AUC 0.940. 482 of the 490 misses are grade 2; 1 of 71 severe and 7 of
  275 proliferative missed. This is the DDR date-named-photo quirk described
  above; it was not tuned against.

- **IDRiD (revision 2, post-hoc):** all 516: QWK 0.750, sensitivity 95.7%,
  specificity 72.0% (rev 1: 64.2%), AUC 0.963; no out-of-range scores.
- **Messidor-2 (revision 2, post-hoc):** QWK 0.372, sensitivity 96.3%,
  specificity 60.5% (rev 1: 40.2%), AUC 0.937; 0 of 110 severe/proliferative
  eyes missed; no out-of-range scores. Still over-refers healthy eyes, which is
  why the README says the cut would be set per site in deployment.
- **README** now shows v1, v2 rev 1 (first look) and v2 rev 2 (labelled
  post-hoc) side by side, plus a paragraph explaining both revisions and the
  dropped member. 100 tests pass (10 skipped: ablation, not run yet).

### Dec 15, overnight: Phase 5 ablation, rebuilt for v2
- **Why rebuilt:** the old ablation script measured v1's fold-0 network on
  APTOS, which is no longer what the app runs, and needed a multi-GB APTOS
  download our disk can't spare. Decision (made overnight, recommended
  option): ablate the shipped v2 grader with data already on disk.
- **How:** ensemble and decision-rule rows re-decide the Kaggle-recorded scores
  on the locked DDR test (no new inference); input rows run the app's own code
  on IDRiD and Messidor-2, the same images through both paths.
- **Findings:** fitted cut points beat naive rounding (sensitivity 71.0% vs
  51.1%); the 4-model average ranks better than any single member (AUC 0.940
  vs 0.926-0.939); adding fold 2 back lowers every figure; feeding the
  CLAHE-enhanced image into the grader hurts badly (Messidor-2 QWK 0.372 to
  0.142), confirming the design of grading the photo as captured. The quality
  gate refused only 3 and 2 images, too few to judge its error rates, and the
  record says so.
- README gained an auto-filled "What each part contributes" table; the
  ablation tests are rewritten for the v2 record and no longer skip.
  110 tests pass, 0 skipped.

### Dec 15, overnight: end-to-end check and an optic disc finding
- **Full pipeline, three demo patients, v2 grader:** all five gradable eyes got
  their true APTOS grade (0, 0, 4, 2, 3; in-sample for v2, so a demo, not
  evidence); the blurred eye was refused with no grade; the grade-4 patient
  was urgent. Lesion counts, vessels and Grad-CAM present on every graded eye.
- **Optic disc limitation found.** One clear demo photo got no disc outline.
  The disc channel (trained on IDRiD's 54 masks only) spreads over far more
  than a disc on other cameras: on 120 sampled Messidor-2 photos it covered
  more than 6% of the frame on 46, no disc was drawn on 17 (14%), and on IDRiD
  (80 sampled) 0. Where it spreads, the size and shape check still picked the
  right region on 31 of 33 drawn outlines (checked by eye on a contact
  sheet); 2 sat beside the disc at the retina's edge.
- **Decision:** tried withholding the outline whenever the channel spreads;
  reverted, because it removed 31 correct outlines to avoid 2 wrong ones.
  Kept the existing rule and recorded the limitation. The real fix is a
  dedicated disc model trained on more cameras (e.g. REFUGE, ORIGA, PAPILA);
  whether those datasets may be used is the owner's call.

### Dec 15: models released, PR opened, dedicated optic disc model
- **GitHub release `models-v2`** (owner approved): grader v2 (4 models), v1,
  lesions, vessels, and later the optic disc model; each downloaded back and
  checked by SHA-256. README and CLAUDE.md point at it.
- **Branch `ai/lesions` pushed, PR #1 opened** (owner approved), after a scan
  for secrets, data and large files.
- **Optic disc datasets:** REFUGE, PAPILA, ORIGA and G1020 have no clear
  licence for a public project (PAPILA's records disagree: GPL 3.0 vs
  CC BY-NC-ND 3.0). Not used.
- **Dedicated disc model instead:** a whole-retina U-Net (EfficientNet-B0,
  512 px) on IDRiD's 54 masks (44 train, 10 selection), with heavy colour,
  exposure and blur augmentation. Best selection Dice 0.952.
- **First test run:** IDRiD test Dice 0.930 vs 0.965 for the old channel,
  because one disc (IDRiD_66) was found but rejected: the app judged its shape
  on the retina squeezed to a square (0.59, real 0.74). Fixed to use the
  photograph's proportions and re-ran (post-hoc fix, stated in the README).
- **After the fix:** IDRiD test Dice 0.966 (old 0.965), worst image 0.853
  (old 0.834); Messidor-2 disc drawn on 120/120 of the earlier sample (old
  103/120) and 1,735/1,744 overall. A 60-photo contact sheet checked by eye:
  every outline present and nearly all on the disc. Shipped.
- **Hosted demo prepared:** banner, IDRiD sample patients, `deploy/space/`
  and `scripts/build_space.py` for a Hugging Face Space (Hyper-21/drishti-ai).

### Next step (resume here)
Phases 1-5 are complete. Remaining is Phase 6: final README read-through,
hosting decision (needs the owner: dataset licences for a public demo), demo
video, and a browser check of the overlays, the guidelines panel and the new
manual-review verdict.

## 2026-12-17: formal light redesign of the web app

- Light theme only, on request ("it must look formal"). The dark palette is gone.
- Colour split by job: deep clinical blue (`--accent`) for anything clickable;
  the warm fundus colours only for the brand mark and clinical severity, so
  orange-red always means "needs a specialist", never "press here".
- Header rebuilt after NHS and GOV.UK service headers: a full-width white band,
  larger mark and name, a plain "Research prototype. Not a medical device." note,
  and the section tabs on their own row.
- Motion: the tab underline slides between tabs; the tab row sticks on scroll
  and a small mark and name fade in beside it (scroll-driven, CSS only); a thin
  travelling line under "Loading…" messages; header text rises in on load. All
  of it is off under reduced motion.
- The screening form is three numbered steps (Photographs, Patient details,
  Grade), and the photo previews are shorter (3:2), so the form no longer reads
  as one crowded block. Interactive controls lost their pill shape; status
  labels keep it.

## 2026-12-17: role-based workspaces

- The three people the app serves now each get their own workspace instead of
  sharing one row of tabs: health worker (screening), eye specialist (review
  queue), programme manager (rollout planner, formerly "deployment simulation").
  A home page explains Drishti and sends each person to their workspace. There
  is no sign-in in this research build, so the role is picked on the home page.
- Layout uses side rails so guidance sits beside the task, not stacked in one
  column. Health worker: a live step tracker and sample patients on the left,
  photo-taking tips and "what happens next" on the right; the result now
  replaces the form, with patient facts and "Next patient" on the left.
  Specialist: worklist filters with live counts (To review, Urgent, Referable,
  Retake needed, Routine, Reviewed). Planner: a plain-language guide to reading
  the table.
- Motion: hero findings appear one by one around a breathing retina; the
  "how it works" line draws as it scrolls in; role cards lift; tracker steps
  tick themselves off; filter changes cross-fade.

## 2026-12-18: viva guide updated for the new website
- Section 5.14 rewritten: how the website talks to the backend, the `#/` pages,
  why the three roles are separated, each workspace's three-column layout, the
  design rules (one colour per meaning, fonts, tokens), how each animation is
  built, and accessibility.
- Section 7 gains the three rounds of the website redesign; section 9 gains six
  website questions; section 11 lists the main frontend files.
