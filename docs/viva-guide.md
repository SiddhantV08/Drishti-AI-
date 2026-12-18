# Drishti-AI: the viva guide

This guide explains the whole project from scratch: the medical problem, what the system does, how every part works and why it was built that way, what the numbers mean, how the project got here, and the questions an examiner is likely to ask. It is written for someone who did not write the code.

Every number in it comes from a measured record in `experiments/`, the same records the README is generated from. If a number here ever disagrees with the README, the README is right and this guide is stale.

---

## Contents

1. [The project in one minute](#1-the-project-in-one-minute)
2. [The medical background](#2-the-medical-background)
3. [Who uses it, and what each person sees](#3-who-uses-it-and-what-each-person-sees)
4. [How the system is put together](#4-how-the-system-is-put-together)
5. [Every part, explained](#5-every-part-explained)
6. [How it was tested, and what the numbers mean](#6-how-it-was-tested-and-what-the-numbers-mean)
7. [How the project got here](#7-how-the-project-got-here)
8. [Limitations, and how to talk about them](#8-limitations-and-how-to-talk-about-them)
9. [Likely viva questions, with answers](#9-likely-viva-questions-with-answers)
10. [Glossary](#10-glossary)
11. [Where things live in the code](#11-where-things-live-in-the-code)

---

## 1. The project in one minute

**Say this if you only get one minute:**

> Diabetic retinopathy is eye damage caused by diabetes. It has no symptoms until it is advanced, and it is a major cause of preventable blindness in India. It can be caught early with a photograph of the back of the eye, but someone has to read that photograph, and rural India has very few eye specialists.
>
> Drishti-AI is a screening system for that gap. A health worker photographs each eye. The system first checks whether the photograph is good enough to read, and asks for a retake if it isn't. It then grades the disease from 0 to 4 with an ensemble of four EfficientNet-B3 networks, and gives a calibrated probability that the patient needs a specialist. It shows its evidence: the lesions, blood vessels and optic disc mapped on the photograph, and the regions that drove the grade. Patients who need a specialist go into a review queue, most urgent first, and an ophthalmologist makes the final decision.
>
> On two test sets it never trained on, from India and France, it ranks patients with ROC-AUC 0.963 and 0.937, catches 95.7% and 96.3% of patients who need referral, and on the French set it missed none of the 110 eyes with severe or proliferative disease. It is a research project, not a medical device.

---

## 2. The medical background

### Diabetic retinopathy (DR)

- **The retina** is the light-sensitive layer at the back of the eye. A **fundus photograph** is a colour photograph of it, taken through the pupil with a **fundus camera**.
- **High blood sugar over years damages the retina's small blood vessels.** They leak, bleed, get blocked, and eventually the eye grows fragile new vessels that can bleed and cause blindness. This is diabetic retinopathy.
- **It is silent.** People usually notice nothing until vision is already lost, so screening people with diabetes regularly is the only way to catch it in time. Treatment (laser, injections) works much better early.

### What a grader looks for: the lesions

| Lesion | What it is | How it looks on a photograph |
|---|---|---|
| **Microaneurysms (MA)** | Tiny bulges in capillary walls. The earliest sign | Very small red dots |
| **Haemorrhages (HE)** | Bleeding into the retina | Larger red blots and flame shapes |
| **Hard exudates (EX)** | Fat and protein leaked from vessels | Sharp-edged yellow-white deposits |
| **Soft exudates (SE)**, also called cotton-wool spots | Small areas of retina starved of blood | Fluffy pale-white patches |
| **Neovascularization** | New fragile vessels. Defines the most severe stage | Fine tangled vessels. **Drishti does not detect this** (see section 8) |

Two landmarks matter too:
- **The optic disc** is the bright circle where the nerve and vessels enter the eye.
- **The macula** is the dark centre responsible for sharp vision. Damage near it threatens sight most.

### The 0–4 grading scale

Drishti uses the **International Clinical Diabetic Retinopathy (ICDR) scale**, the same one the datasets use:

| Grade | Name | Meaning |
|---|---|---|
| 0 | No apparent DR | Nothing visible |
| 1 | Mild NPDR | Microaneurysms only |
| 2 | Moderate NPDR | More than just microaneurysms, less than severe |
| 3 | Severe NPDR | Many haemorrhages, venous changes, or abnormal vessels within the retina |
| 4 | Proliferative DR (PDR) | New vessel growth or bleeding into the eye. Most dangerous |

*NPDR* = non-proliferative DR.

### "Referable" DR

- **Referable means grade 2 or above:** the patient should see an eye specialist. Grades 0 and 1 can wait for the next routine screening.
- This is the single most important decision the system makes, and the standard cut in DR screening research.
- In the code it is one constant, `REFERABLE_FROM_GRADE = 2` in `backend/app/contract.py`, so every part of the system uses the same definition.

---

## 3. Who uses it, and what each person sees

**The patient never uses the app.** Three people do, and each has their own workspace (the home page asks which one you are; a real deployment would have each person sign in):

| Role | Where they are | What they do in Drishti |
|---|---|---|
| **Health worker** | At a rural clinic, with the fundus camera | Photographs each eye, enters the patient's details, gets the grade and evidence, prints a report |
| **Eye specialist (ophthalmologist)** | Remote, often hours later | Works through the review queue, most urgent first; confirms, overrides, or asks for a new photograph. Can look up Indian guidelines in place |
| **Programme manager** | District health office | Uses the rollout planner to check, before launching, whether the specialists can keep up with the referrals |

**The design principle:** the AI never makes the final call. It sorts and explains; a specialist decides.

---

## 4. How the system is put together

```
  Browser (React + TypeScript)
     |   photographs + patient details
     v
  FastAPI backend (Python)  --->  SQLite database (screenings, reviews)
     |
     v  backend/app/services/pipeline.py, per eye, in this order:
  1. Quality gate        focus, light, framing           -> ungradable? stop, ask for a retake
  2. Enhancement         CLAHE, only for borderline photos (re-checked and shown; the grader sees the original)
  3. Grader              4 EfficientNet-B3 networks (ONNX) -> severity score -> grade 0-4
  4. Calibration         Platt scaling -> probability of referable DR
  5. Explanation         Grad-CAM attention map
  6. Lesions             U-Net: MA, HE, hard and soft exudates
  7. Anatomy             U-Net: vessels; U-Net: optic disc
     |
     v
  Fusion                 the worse eye decides grade, referral and priority
     |
     +--> review queue (specialist), PDF report, guideline assistant
```

**Key technologies:**
- **PyTorch and timm** for training.
- **ONNX Runtime** to run the trained models in the app. ONNX is a portable model format, so the server doesn't need PyTorch or a GPU.
- **FastAPI** for the web API.
- **Pydantic** for the data contract.
- **SQLite** for storage.
- **ReportLab** for the PDF.
- **React 19, Vite and TypeScript** for the website.

**The contract.** `backend/app/contract.py` defines exactly what a result looks like (grade, quality, lesions, priority and so on), and `frontend/src/api.ts` mirrors it. Both sides agree on the shape of the data, so the website can't misread a result.

---

## 5. Every part, explained

Each part follows the same pattern: **what it does → how it works → why it was built this way → its numbers.**

### 5.1 The quality gate (`backend/app/services/quality.py`)

**What.** Before any grading, it scores the photograph on three things and labels it *gradable*, *borderline* or *ungradable*. An ungradable photograph is **never graded**. The health worker is told what's wrong ("out of focus", "too dark", "retina off-centre") and asked to retake it.

**How.** It uses classical image measurements, with no machine learning, measured at a fixed 1,024 px so every camera is judged on the same scale:
- **Focus:** the variance of the **Laplacian** (a filter that responds to edges and fine detail) on the green channel inside the retina, divided by the retina's average brightness. A blurred image has little fine detail, so the value collapses.
  - Dividing by brightness was a measured fix: without it, a perfectly sharp but dim photograph was wrongly called "out of focus".
  - The reference value was fitted on 40 real photographs against artificially blurred copies.
- **Illumination:** average exposure (ideal around 45% brightness), the share of blown-out pixels, and the difference between the top and bottom halves (uneven light).
- **Field of view:** how much of the frame the retina fills, and whether it is centred.

**Why.** The most dangerous thing a screening AI can say is a confident "no disease" about a photograph it cannot actually see. The gate makes that impossible: `fusion.gate()` strips any grade from an ungradable eye, whatever any other code does.

### 5.2 Enhancement (`backend/app/services/enhancement.py`)

**What.** A borderline photograph gets one enhancement attempt: **CLAHE** (Contrast Limited Adaptive Histogram Equalisation, 8×8 tiles, clip limit 3.0), which brightens and evens out contrast region by region. The enhanced version is re-checked by the quality gate and shown to the health worker. An ungradable photograph is never enhanced into gradability.

**Important nuance (a good viva point).** The ablation study (section 6.5) showed that feeding CLAHE-enhanced photographs **to the grader** makes it much worse:
- Messidor-2 agreement (QWK) fell from 0.372 to 0.142.
- ROC-AUC fell from 0.937 to 0.888.

So the grader always reads the photograph **as captured**. Enhancement is only for the quality re-check and for the person looking at the screen (`pipeline.py` says so in a comment beside the call).

### 5.3 The grader (`backend/app/services/classifier.py`, trained by `experiments/classification_v2/train_v2.py`)

The heart of the project.

**Preprocessing ("Ben Graham" method, from a Kaggle-winning DR solution):**
1. Crop away the black border around the circular retina.
2. Resize to 512 × 512.
3. Subtract a heavily blurred copy of the image (`4·image − 4·blur + 128`). This removes slow lighting differences between cameras and makes small lesions stand out.

The app runs exactly the same preprocessing as training did, and a test checks that byte-for-byte.

**The network: EfficientNet-B3.**
- A convolutional neural network (CNN) from the EfficientNet family, which scales width, depth and image resolution together. B3 is a mid-sized member.
- It starts from **ImageNet-pretrained** weights (already good at general visual features) and is **fine-tuned** on retina photographs. This is **transfer learning**.

**The output: ordinal regression, not 5-way classification.** This is a design choice worth knowing well.
- Instead of five separate probabilities ("is it grade 0? grade 1? …"), the network outputs **one number**, a severity score on a continuous scale.
- The score is then cut at **four fitted boundaries** to give grade 0–4.
- *Why:* grades are ordered. Grade 3 is between 2 and 4, and mistaking 4 for 3 is less bad than mistaking 4 for 0. A single score respects that order.
- *Why:* the referral decision is just the grade-2 boundary, so **the grade and the referral decision can never contradict each other**. With five separate class probabilities, the system could say "grade 1" yet "probably referable".
- *Training loss:* **Smooth L1** (a regression loss that behaves like squared error for small mistakes and like absolute error for large ones, so outliers don't dominate).

**Training (on Kaggle's free GPUs, 2 × NVIDIA T4):**

| Setting | Value | Plain meaning |
|---|---|---|
| Training images | APTOS 2019 (3,662) + DDR train split | About 4× what v1 saw |
| Image size | 512 px | |
| Epochs | 15 | Passes over the training data |
| Batch size | 32 | |
| Optimiser | AdamW, learning rate 3e-4, weight decay 1e-4 | AdamW adapts the step size per weight; weight decay discourages over-large weights |
| Learning rate schedule | 1 warm-up epoch, then cosine decay | Start gently, then slowly lower the step size |
| EMA | Decay 0.999 | Keeps a smoothed average of the weights, usually more stable than the last step |
| Mixed precision | Yes | Faster, less GPU memory |
| Augmentation | Random mirror, any rotation, 0.9–1.1× zoom, ±15% contrast, small brightness shift | Shows the network the same eye under camera-like variation; a retina has no "right way up" |
| Cross-validation | 5 folds, seed 42 | See below |

**5-fold cross-validation.**
- The training images are split into 5 parts. Five models are trained, each holding out a different part.
- Every training image therefore gets a prediction from a model that never saw it, called an **out-of-fold** prediction. Those are used to fit the cut points honestly.
- The five models are then used together as an **ensemble**.

**The ensemble, and why it has four members, not five.**
- Each member's score is averaged with its score on the **mirror image** (test-time augmentation), then the members are averaged.
- Averaging several models reduces random error. The ablation confirms it: the ensemble's ROC-AUC is 0.940, against 0.926–0.939 for single members.
- **Fold 2's model was dropped.** On a handful of ordinary photographs it produced absurd scores (one healthy photo scored 4,223, when real scores run from about −1 to 6), and that broke the calibration fit. It was also the weakest member. Shipping four members was the fix.
- **A safety guard came with it.** If any photograph ever produces a score outside the range real photographs produce, that eye gets **no grade** and is marked "needs ophthalmologist grading". It can never make a patient look healthy.

**Export.** The four networks are exported together as **one ONNX file**. The export is checked against PyTorch on 328 photos; the average difference was 0.0002.

**v1 vs v2.**
- **v1 (from the hackathon):** EfficientNet-B0 at 456 px, trained on APTOS alone.
- **v2 (this project):** EfficientNet-B3 at 512 px, on APTOS plus DDR, four-member ensemble.
- v1's numbers stay in the README beside v2's, so the improvement is shown rather than claimed.

### 5.4 Cut points and calibration (`scripts/fit_v2_operating_point.py`)

**Cut points: turning the score into a grade.**
- Four boundaries are chosen to maximise **quadratic weighted kappa** (QWK: agreement with the true grades, where big mistakes cost more; see section 6.2).
- There is one constraint: the grade-2 boundary, which *is* the referral decision, must catch **at least 90% of referable patients** in the selection data.
- The search tries every candidate cut (coordinate ascent), because QWK jumps in steps and a smooth optimiser can get stuck.

**The data used to choose them.** The **selection set** is images the model never trained on and that are not in any test set:
- APTOS and DDR-train, scored out-of-fold,
- plus DDR's official validation split.

The test sets are **never** used to choose anything.

**Revision 1 vs revision 2 (be ready to explain this honestly).**
- **Revision 1** fitted the cuts on DDR's validation split alone. On the external sets it **over-referred**: on Messidor-2 it sent 60% of healthy patients to a specialist (specificity 40.2%).
- **The cause was found in the selection data, not the test data.** The sources disagree about where a 90%-sensitive cut sits: 1.62 on APTOS, 0.77 on DDR's validation split. Fitting on one source let that source's quirks decide.
- **Revision 2** refits on all sources pooled.
- Because revision 2 was chosen *after* the external results were seen, its external numbers are labelled **post-hoc** in the README. Revision 1's first-look numbers are kept beside them.
- In a real deployment, each site would set its cut from a small sample of its own graded patients.

**Calibration (Platt scaling): turning the score into an honest probability.**
- A raw score of, say, 1.8 isn't a probability. **Platt scaling** fits a logistic curve that maps the score to "probability this patient is referable".
- **Calibrated** means it is honest: among patients given 80%, about 80% really are referable.
- It is measured with **ECE** (expected calibration error: average gap between the stated probability and the observed rate; lower is better) and the **Brier score**.
- Calibration is fitted on the training population and its error is **measured, not refitted**, on each external set. That's why the README shows it drifting on new populations; the drift is reported, not hidden.

### 5.5 The attention map: Grad-CAM (`backend/app/services/explain.py`)

**What.** A heatmap of which regions of the photograph most influenced the grade.

**How, and a clever detail.**
- Grad-CAM normally needs gradients (a backward pass through the network).
- But this network ends in **global average pooling followed by one linear unit**. For that architecture, Grad-CAM's channel weights are exactly the final layer's own weights, which makes it identical to the simpler **CAM**.
- So the heatmap is computed from the ONNX model with plain arithmetic: no PyTorch, no gradients, at request time. For the ensemble, each member's map is computed and combined.

**What it is not.** It shows *influence*, not proof of a lesion. The app labels it "Regions that influenced the grade. Not proof that a lesion is there.", and that is exactly why a separate lesion detector exists.

### 5.6 Lesion segmentation (`experiments/lesions/train_lesions.py`, `backend/app/services/lesions.py`)

**What.** For every pixel, it says whether it belongs to a microaneurysm, haemorrhage, hard exudate or soft exudate. The app draws them in colour and counts the regions.

**How.**
- **Model: a U-Net** with an EfficientNet-B3 encoder. A U-Net is the standard segmentation network. It first shrinks the image to understand it (encoder), then expands back to full size (decoder), with "skip connections" that carry fine detail across.
- **Data:** IDRiD (54 training images, pixel-level masks drawn by experts) and DDR's lesion set (383 training images).
- **Working resolution 1,440 px, trained on random 512 px tiles.** Microaneurysms are only about 17 pixels wide even at that size; at 512 px for the whole eye they would vanish.
- **Loss:** binary cross-entropy (BCE) plus soft Dice, per lesion type, only where that type is annotated.
- **Training:** 12,000 steps, batch 8, OneCycle learning-rate schedule, on the laptop GPU (RTX 4060).
- **Model selection** used DDR's validation split only (best mean AUPR 0.616 on validation).

**A real bug that was found and fixed (a good story for the viva).**
- In the first run, **soft exudates collapsed**: validation AUPR fell from 0.49 to 0.02 while the other lesions kept improving.
- *Cause:* the Dice term was applied even to batches containing no soft exudates. On an empty target, Dice is minimised by predicting nothing, and soft exudates are rare, so they were pushed to silence.
- *Fix:* apply Dice only to lesion types present in the batch (BCE still covers the negatives). The second run fixed it.

**A data bug.** One IDRiD mask (`IDRiD_81_EX.tif`) is the only one with an alpha channel, and the loader read the opaque alpha as "every pixel is exudate". It was caught because one image's score made no sense next to the others. After the fix, IDRiD hard-exudate AUPR went from 0.244 to 0.846.

**Results (AUPR, IDRiD's own challenge metric; Dice in brackets), on test images never trained on:**

| Lesion | IDRiD test (27 images) | DDR test (225 images) |
|---|---|---|
| Microaneurysms | 0.406 (0.454) | 0.156 (0.255) |
| Haemorrhages | 0.664 (0.661) | 0.480 (0.515) |
| Hard exudates | 0.846 (0.779) | 0.535 (0.572) |
| Soft exudates | 0.553 (0.659) | 0.411 (0.502) |

**Why the scores differ by lesion:**
- Microaneurysms are tiny and easily confused with noise, so they are the hardest everywhere.
- Hard exudates are bright and sharp-edged, so they are the easiest.
- DDR is harder than IDRiD because its photos are more varied.

### 5.7 Optic disc (`experiments/optic_disc/train_disc.py`)

- **What:** outlines the optic disc. It's for display only; nothing downstream depends on it.
- **The problem it solved:** the lesion network's disc output learned from one camera (IDRiD) and on other cameras sometimes fired across ordinary retina.
- **The fix:** a dedicated U-Net (EfficientNet-B0 encoder) that sees the **whole retina at once** at 512 px, trained on IDRiD's 54 disc masks under **heavy colour, exposure and blur variation** to stand in for other cameras.
- The app also checks the shape: it draws only a region that is disc-shaped (size, fill and aspect bounds taken from all 81 IDRiD masks). Otherwise it draws nothing rather than something wrong.

**Results:**

| | IDRiD test Dice | IDRiD test IoU | Disc drawn, Messidor-2 sample |
|---|---|---|---|
| Dedicated disc model (shipped) | 0.966 | 0.936 | 120 of 120 |
| Previous: lesion network's disc output | 0.965 | 0.933 | 103 of 120 |

On all 1,744 Messidor-2 photographs a disc is drawn on 1,735. Messidor-2 has no disc masks, so that count shows how often a disc is drawn, not whether it's in the right place.

### 5.8 Blood vessels (`experiments/vessels/train_vessels.py`)

- **What:** marks every blood vessel.
- **Data:** **FIVES**, 800 expert-annotated photographs at 2048 px, covering normal eyes, DR, glaucoma and AMD (age-related macular degeneration).
- **Model:** U-Net, EfficientNet-B3 encoder, 8,000 steps (stopped early when it stopped improving), 512 px tiles from 1,440 px.
- **Result on FIVES's official 200-image test set, at full resolution:** Dice **0.928**, sensitivity 0.915, specificity 0.994, ROC-AUC 0.993. It is consistent across disease groups (Dice 0.921–0.940).
- **A real bug that was caught:**
  - The first evaluation gave Dice 0.909, but a safety test failed: the app's output didn't match training's output on a demo photo.
  - *Cause:* a helper in the evaluation code switched the model back into **training mode**. In training mode, batch normalisation updates its statistics from whatever it sees, so the test images were silently changing the model.
  - The 0.909 figure was thrown away. Both evaluation scripts now refuse to score a test set unless the model is in evaluation mode.

### 5.9 Fusion: from two eyes to one patient (`backend/app/services/fusion.py`)

- **The worse eye decides** the patient's grade, referral and priority. A patient with one healthy eye and one grade-4 eye is a grade-4 patient.
- **Priority:**
  - grade 4 → **urgent**,
  - grade 2–3 → **review**,
  - grade 0–1 → **low**,
  - no readable eye → **recapture**.
- **Ungradable eyes and out-of-range scores** carry no grade. An eye that needs manual grading makes the patient urgent and can never let them be called non-referable.

### 5.10 Review queue and storage (`backend/app/db.py`)

- Every screening is stored in **SQLite**, with tables `patients`, `screenings` and `reviews`.
- The queue is sorted **in the database query**, most urgent first, so the ordering is a property of the system, not of a web page.
- The specialist can:
  - **confirm** the AI's grade,
  - **override** it with their own grade,
  - **request a recapture** (a new photograph).

### 5.11 PDF report (`backend/app/services/report.py`)

- Built with **ReportLab** from the **stored** result, never by re-running the models. The PDF says exactly what the screen said when the health worker acted, even after a model upgrade.
- It carries the same safety labels as the screen: no grade on an ungradable eye, lesion counts labelled as detector output, the attention map labelled as influence.

### 5.12 Guidelines assistant (`backend/app/services/rag.py`)

- **What:** the specialist types a question ("When should a patient with moderate NPDR be reviewed?") and gets answers **quoted word-for-word** from published Indian guidelines, with citations.
- **How:** **BM25** ranks passages by how well their words match the question (the classic search-engine algorithm, a refined TF-IDF).
  - The top passages' best-matching sentences are quoted verbatim.
  - If nothing matches well enough (score below 5.0), it says so instead of guessing.
- **The library:** three open-access papers from the *Indian Journal of Ophthalmology*, plus documentation generated from this project's own measured results.
- **Why no ChatGPT-style model:** a language model can invent plausible but wrong medical advice. Quoting only real text means it **cannot** invent anything. It also costs nothing to run. This is "retrieval" without "generation"; strictly, an **extractive** RAG.

### 5.13 Rollout planner, the deployment simulation (`backend/app/services/simulation.py`)

**What.** Simulates a district screening programme over a working year, before it is launched.

**How.** A **stochastic discrete-time simulation**, run day by day:
1. Patients arrive at health centres at random (Poisson arrivals) and queue for the camera.
2. Each photograph is uploaded over the centre's internet link and read by the AI.
3. The quality gate sends some patients back for a retake the next day.
4. The rest are flagged referable or not, using the model's **measured** sensitivity and specificity.
5. Flagged patients wait in a queue for specialists, who give limited hours a day to screening review.

Work not finished today carries over, so backlogs and waiting times **emerge** from the simulation rather than from a formula. Each scenario runs 20 times with fixed random seeds, so the numbers are repeatable.

**Measured vs assumed.** This is kept strictly apart:
- **Measured:** the model's sensitivity and specificity, from Messidor-2.
- **Sourced:** prevalence, 5.1% of screened patients referable, from India's National Diabetic Retinopathy Survey 2015–19.
- **Assumed:** staffing, bandwidth and timings, and labelled as such.

**The result.**
- Scenarios A–C keep up with demand.
- Scenario D (200,000 patients, 2 doctors at 1 hour a day) is the stress test: the doctors are 100% busy and the slowest tenth of referred patients wait **185 days**. That shows the real bottleneck is specialist time, not the AI.

### 5.14 The website (`frontend/src/`)

**Stack.** React 19 with TypeScript, built by Vite. No UI library and no router library: the pages are plain components with their own CSS file beside them, which keeps the bundle small and every style easy to trace.

**How it talks to the backend.** Every call goes through one file, `api.ts`, using the browser's `fetch`:

| Call | Used by |
|---|---|
| `POST /screening/analyze` (both photos and patient details) | Health worker |
| `GET /review/queue`, `GET /screening/<id>`, `POST /review/<id>` | Eye specialist |
| `POST /clinical/ask` | Guidelines assistant |
| `GET /screening/<id>/report.pdf` | The PDF report link |
| `GET /simulation/scenarios` | Programme manager |

The backend address comes from `VITE_API_BASE`, defaulting to `http://localhost:8000`. The TypeScript types in `api.ts` mirror `contract.py`, so a field renamed on one side breaks the build instead of silently showing nothing.

**Pages and routing.** Where you are is kept in the URL after the `#` (`lib/route.ts`):

| Address | Page | Who |
|---|---|---|
| `#/` | Home: what Drishti does, choose your role, the four steps of a screening | Anyone |
| `#/screen` | Screening workspace | Health worker |
| `#/queue`, `#/queue/<id>` | Review queue, and one case | Eye specialist |
| `#/sim` | Rollout planner | Programme manager |

Why the hash: a specialist works the queue for hours, so a case must survive a page refresh and be sendable to a colleague as a link. The hash gives that without a router library or server configuration.

**Why the roles are separated.** An earlier version showed every feature as tabs on one page, so the person being screened appeared to have access to the specialists' queue and the planning tool. In reality the patient never touches the app: the health worker does the screening, the specialist reviews, and the manager plans. Each now gets their own workspace, and a bar under the header says which role you're in, with a "Change role" link. There's no sign-in yet (see section 8).

**Each workspace: a three-column layout.** Each page keeps the main task in the middle and moves help and context to side rails, so nothing is crowded in one place:

| Workspace | Left rail | Middle | Right rail |
|---|---|---|---|
| Health worker, before grading | A checklist that ticks itself as photos and details are added (clicking a step scrolls to it); sample patients | The form in three numbered steps: photographs, patient details, grade | Tips for a good photograph; what happens after grading |
| Health worker, after grading | Patient facts; "Next patient" and "Change photographs"; which model and cut-offs produced the result | Each eye: photograph, attention map or detector maps, quality bars | The verdict: grade, referral, the 0–4 ladder, probability, retake notices, PDF download |
| Eye specialist | Filters with live counts: to review, urgent, referable, retake needed, routine, reviewed | The list, or the opened case with confirm, override or request-recapture and the guidelines assistant | |
| Programme manager | | The scenario table | How to read a row, and which inputs are measured versus assumed |

On narrow screens the rails stack above and below the middle column, so it works on a tablet or phone.

**Design.** A formal light theme modelled on the NHS and GOV.UK service design systems, the standard for public health websites:
- **Colour has one meaning each.** One clinical blue (`--accent`) marks anything you can click. Warm fundus colours mark clinical severity only, so orange-red always means "needs a specialist", never "button".
- **Type.** Source Serif 4 for headings, IBM Plex Sans for text, IBM Plex Mono for numbers and IDs, on a 16 px base size.
- **Shapes.** Squarer corners on buttons and cards for a formal feel; rounded pills only for status tags such as "Urgent".
- **Tokens.** Every colour, size and spacing is a variable in `styles/tokens.css`, so the whole look changes from one file.
- **Light only, on purpose.** A clinic tool should look like a clinical document, not a gaming app; the photographs keep their own dark frames.

**Motion.** Subtle, never decorative for its own sake, and all of it turned off when the user's system asks for reduced motion:

| Effect | How it's done |
|---|---|
| Pages cross-fade when you change page or open a case | The browser's **View Transitions API** (`document.startViewTransition`, in `lib/route.ts`) |
| The small Drishti mark fades into the role bar as the big header scrolls away | **Scroll-driven CSS animation** (`animation-timeline: scroll(root)`) |
| The line joining the home page's four steps draws itself; result cards ease in | Scroll-driven animation tied to an element's visibility (`animation-timeline: view()`) |
| Home page retina: vessels draw in, disc breathes, a ring turns, findings appear one by one | Plain CSS keyframes on an SVG |
| The severity ladder counts up to the patient's grade; quality and lesion bars fill | CSS transitions |
| A light sweeps across the photos while grading; a thin line runs under "Loading…" text | CSS keyframes |

Scroll-driven animations are wrapped in `@supports`, so browsers without them simply show the finished state. No JavaScript animation library is used.

**Accessibility.** Real buttons and form fields (keyboard-usable), tab controls marked with `role="tab"`, text descriptions on the photographs (decorative overlay layers are hidden from screen readers), colour never the only signal (every severity colour also has a word), and reduced-motion support throughout.

---

## 6. How it was tested, and what the numbers mean

### 6.1 The golden rule: never test on what you trained on

Data is split by **role**, and the test sets are **locked**:

| Role | Data | Used for |
|---|---|---|
| Training | APTOS 2019, DDR train | Learning the weights |
| Selection | Out-of-fold scores on training data, DDR validation | Choosing cut points, calibration, checkpoints, thresholds |
| **Locked test** | DDR test (3,759 images) | Scored once; never used to choose anything |
| **External test** | IDRiD (India, 516), Messidor-2 (France, 1,744) | Different countries, cameras and clinics; never trained on |

**External validation** is the strongest evidence a model generalises: a model can score well on its own dataset because it learned that dataset's camera quirks, and external sets expose that. Messidor-2 uses Google's **specialist-adjudicated** grades (three retina specialists agreeing), which makes it a high-quality reference.

### 6.2 The metrics, in plain words

| Metric | Plain meaning | Good value |
|---|---|---|
| **Sensitivity** (recall) | Of the patients who truly need referral, how many were caught | High. Missing a sick patient is the worst error |
| **Specificity** | Of the patients who don't need referral, how many were correctly left alone | High. Low specificity floods the specialists |
| **ROC-AUC** | If you pick one referable and one non-referable patient at random, how often the model scores the sick one higher. Independent of where the cut is set | 0.5 = coin toss, 1.0 = perfect |
| **QWK** (quadratic weighted kappa) | Agreement between predicted and true grades 0–4, adjusted for chance, with big mistakes punished more | 0 = chance, 1 = perfect; above 0.8 is strong |
| **Dice** | Overlap between predicted and true regions: 2 × overlap ÷ (predicted + true) | 1.0 = identical |
| **IoU** | Overlap ÷ union. A stricter cousin of Dice | 1.0 = identical |
| **AUPR** | Area under the precision-recall curve. Better than ROC-AUC when positives are rare, as lesion pixels are | Higher is better; compare against the share of positive pixels, not 0.5 |
| **ECE** | Average gap between stated probability and observed rate | Lower is better; 0 = perfectly honest |

**The sensitivity–specificity trade-off.** Moving the referral cut lower catches more sick patients (higher sensitivity) but refers more healthy ones (lower specificity). **ROC-AUC doesn't depend on the cut**, which is why it is the fairest number to compare across populations.

### 6.3 Grading results

**Locked DDR test (v2) and APTOS cross-validation (v1):**

| | v1, APTOS 5-fold CV | v2, DDR test (locked) |
|---|---|---|
| QWK | 0.902 | 0.804 |
| Referable sensitivity | 95.5% | 71.0% |
| Referable specificity | 91.5% | 96.4% |
| ROC-AUC | 0.979 | 0.940 |
| Images | 3,662 | 3,759 |

**Don't compare these two columns directly.** v1's figures come from cross-validation on its own training dataset, which is always optimistic. v2's come from a locked test set of a harder dataset. The fair comparison is the external table below.

**External test sets (never trained on):**

| Test set | Model | QWK | Sensitivity | Specificity | ROC-AUC |
|---|---|---|---|---|---|
| IDRiD (India), 516 | v1 | 0.746 | 83.9% | 87.6% | 0.932 |
| IDRiD | v2 rev 1 | 0.672 | 96.3% | 64.2% | 0.962 |
| IDRiD | v2 rev 2 (post-hoc cut) | 0.750 | 95.7% | 72.0% | 0.963 |
| Messidor-2 (France), 1,744 | v1 | 0.527 | 43.5% | 95.0% | 0.822 |
| Messidor-2 | v2 rev 1 | 0.220 | 98.5% | 40.2% | 0.938 |
| Messidor-2 | v2 rev 2 (post-hoc cut) | 0.372 | 96.3% | 60.5% | 0.937 |

**How to read it:**
- **v2 ranks patients far better than v1 everywhere:** on Messidor-2, ROC-AUC rose from 0.822 to 0.937. That is the clearest improvement.
- **v1 missed more than half the referable patients on Messidor-2** (43.5% sensitivity). v2 catches 96.3%.
- **v2's specificity on Messidor-2 (60.5%) is the weak point:** it refers many healthy patients. The cut was set to favour sensitivity, because in screening a missed patient can go blind while an extra referral costs a specialist a few minutes. A real site would tune the cut on its own patients.
- **Messidor-2's QWK is low** partly because QWK punishes the many grade-0 and grade-1 eyes pushed up by a sensitivity-first cut. ROC-AUC is the fairer cross-population comparison.

### 6.4 What matters most: which sick eyes are missed

A single sensitivity number can't tell apart a tool that misses moderate disease and one that misses proliferative disease. So misses are broken out by true severity:
- **On Messidor-2, v2 missed none of the 110 severe or proliferative eyes** (75 severe, 35 proliferative). Its 17 misses were all grade 2, out of 347 moderate eyes.
- On v1's APTOS cross-validation:
  - 99.4% of sight-threatening eyes (grade 3+) were caught.
  - Most misses were grade 2, the mildest referable grade.
- Every miss is listed by image ID in `experiments/failures/failures.json`.

### 6.5 The ablation study: does each part earn its place?

An **ablation** removes or swaps one technique, keeps everything else the same, and measures the difference. On the locked DDR test:

| Variant | QWK | Sensitivity | ROC-AUC | Lesson |
|---|---|---|---|---|
| Shipped pipeline | 0.804 | 71.0% | 0.940 | |
| Rounded scores instead of fitted cuts | 0.754 | 51.1% | 0.940 | Fitting the cuts matters a lot for sensitivity |
| Single members alone | 0.782–0.810 | 68.3–73.3% | 0.926–0.939 | The ensemble ranks better than any member |
| Five members (fold 2 added back) | 0.796 | 70.1% | 0.938 | Dropping fold 2 didn't cost anything |
| CLAHE photo into the grader (Messidor-2) | 0.142 vs 0.372 | | 0.888 vs 0.937 | Grade the photo as captured |

**Not measured, and said so:** the ordinal head against a 5-class softmax head (it would need a second network trained), and removing the mirror averaging (it is built into every recorded score).

### 6.6 Engineering checks

- **113 automated tests** (pytest) cover the pipeline rules, the quality gate, preprocessing parity, the result contract, the PDF, the assistant, the simulation, and whether the README is in sync with the results.
- **The README's numbers are generated from the result files** by `scripts/build_readme.py`, and a test fails if the README is ever out of date. No result figure is typed by hand.
- **Exported ONNX models are checked against PyTorch** before they ship.

---

## 7. How the project got here

| Stage | What happened |
|---|---|
| **Origin** | Started as a team entry for **Smart India Hackathon 2026** (problem SIH26038): a working app with grader v1 (EfficientNet-B0, APTOS only), the quality gate and a basic interface. Then continued solo as a CV project, aiming for no compromise on accuracy or honesty |
| **Phase 0: setup** | Moved the repo out of OneDrive, fixed Windows-specific crashes (an old system copy of an ONNX Runtime library being loaded), fixed the data download scripts, and re-ran the IDRiD validation to confirm v1 reproduced exactly on the new machine |
| **Phase 1: grader v2** | Designed v2 (B3, 512 px, APTOS + DDR, 5-fold ensemble). Trained on Kaggle, which took several attempts:<br>• crashes on the two-GPU setup (an NVIDIA library issue),<br>• out-of-memory deaths partway through (data-loading workers piling up),<br>• long GPU queues.<br>Finished folds were saved so restarts never redid them. Then: cut points and calibration, the locked DDR test, the IDRiD and Messidor-2 validations, revision 2 of the cut, the fold-2 discovery, the 4-member ensemble and the score guard |
| **Phase 2: lesions** | The U-Net on IDRiD + DDR. Run 1 exposed the soft-exudate collapse (loss bug); run 2 fixed it. The RGBA mask bug was caught at test time |
| **Phase 3: anatomy** | The vessel model on FIVES (with the training-mode evaluation bug caught and fixed); then the dedicated optic disc model |
| **Phase 4: learned quality model** | **Deliberately skipped:** the classical gate already works and is calibrated, and a learned one needs a dataset too large for the machine |
| **Phase 5: product** | The PDF report, the extractive guidelines assistant, the stochastic simulation (replacing a planned MATLAB/Simulink model and a single capacity formula), and the ablation study |
| **Phase 6: presentation** | A README generated from the results, model weights published as a GitHub release (`models-v2`), an animated README and social preview card, and the website redesign below |
| **Website redesign** | Three rounds driven by feedback. (1) A warm theme with dark mode. (2) A formal light-only theme after the NHS and GOV.UK design systems, with a bigger header and a numbered form. (3) Separate workspaces for the three roles, with side rails, after noticing that the patient-facing view was exposing the specialists' queue and the planning tool |

**A theme worth saying out loud:** several of the most important moments were **bugs caught by tests or by a number that didn't make sense** (the soft-exudate collapse, the training-mode evaluation, the RGBA mask, fold 2's runaway scores, the focus metric failing on dim photos). Each time, the wrong number was thrown away rather than reported, and a check was added so it can't recur.

---

## 8. Limitations, and how to talk about them

Owning limitations confidently scores better than hiding them.

| Limitation | How to say it |
|---|---|
| **Not clinically validated** | "All results are on public benchmark datasets. A clinical claim would need a prospective study in real clinics, with ethics approval. This is research." |
| **Specificity on Messidor-2 is 60.5%** | "The cut favours sensitivity, because a missed patient can lose sight. ROC-AUC of 0.937 shows the ranking is strong; a deployment would set the cut from a sample of its own patients." |
| **Revision 2's external numbers are post-hoc** | "I saw the external results before choosing revision 2, so I label those numbers post-hoc and keep revision 1's first-look numbers beside them. The fix itself was found in the selection data, not the test data." |
| **Neovascularization not detected** | "No public dataset has pixel-level annotations for new vessels, so there's nothing to train or test on. The grader still sees whole images labelled grade 4." |
| **Grad-CAM isn't proof** | "It shows influence, not lesions; that's why a separate lesion detector exists." |
| **Calibration drifts on new populations** | "Calibration is population-specific. I measure the drift on each external set instead of refitting on test data." |
| **Optic disc trained on one camera** | "Heavy augmentation stands in for other cameras, and the app draws nothing rather than a wrong shape. It's display-only." |
| **The assistant uses word overlap** | "BM25 can return a long passage that only partly answers. The trade-off was deliberate: it can never invent advice." |
| **No authentication** | "Roles are chosen on the home page in this build; a deployment needs sign-in and access control, plus data-protection compliance for patient data." |

---

## 9. Likely viva questions, with answers

**About the problem**

**Q: Why diabetic retinopathy?**
It is common (diabetes is widespread in India), silent until late, preventable with early treatment, and detectable from a single photograph. The bottleneck is specialists to read the photographs, which is exactly what software can help sort.

**Q: Why grade 2 as the referral cut?**
It's the standard definition of referable DR in screening programmes and research: moderate NPDR and above warrants a specialist. It's one constant in the code, so everything agrees on it.

**About the model**

**Q: Why EfficientNet-B3?**
Good accuracy for its size; it scales width, depth and resolution together. B3 at 512 px fits the free Kaggle GPUs and still sees small lesions. Pretrained ImageNet weights give transfer learning, which matters with only thousands of medical images.

**Q: Why regression (ordinal) instead of classification?**
Grades are ordered, and a single severity score respects that order. Mistaking 4 for 3 is mild; mistaking 4 for 0 is severe. And because the referral is just the grade-2 boundary on the same score, the grade and the referral can never contradict each other.

**Q: What is Smooth L1 loss?**
A regression loss: squared error for small errors (smooth near zero), absolute error for large ones (so outlier labels don't dominate training).

**Q: Why cross-validation and an ensemble?**
Five folds give every training image an honest out-of-fold prediction for fitting the cuts, and five models trained on different data average away each other's random errors. The ablation shows the ensemble ranks better than any single member.

**Q: Why four members, not five?**
Fold 2's model produced runaway scores (one healthy photo scored 4,223) on a few ordinary photographs, which broke the calibration fit. It was also the weakest member. Dropping it cost nothing measurable, and the app now withholds a grade if any score ever falls outside the real range.

**Q: What is test-time augmentation?**
Predicting on the photo and its mirror image and averaging the two. It's cheap and smooths out sensitivity to orientation.

**Q: What preprocessing did you use and why?**
Ben Graham's method: crop the black border, resize, and subtract a blurred copy. That removes lighting differences between cameras and highlights small lesions. Training and the app use identical code, and a test checks it.

**Q: How did you choose the cut points?**
I maximised quadratic weighted kappa on the selection set, with a constraint that the referral boundary catches at least 90% of referable patients. The test sets were never used.

**Q: What is calibration and why does it matter?**
A calibrated probability means what it says: 80% means about 80 of 100 such patients are referable. I used Platt scaling (logistic regression on the score), measured with ECE. A clinician can only trust a probability that is honest.

**Q: How does Grad-CAM work here without gradients?**
The network ends in global average pooling plus one linear unit. For that structure, Grad-CAM's channel weights equal the final layer's own weights, so it reduces exactly to CAM: a weighted sum of the last feature maps. That's computable from the ONNX model with numpy.

**About segmentation**

**Q: What is a U-Net?**
An encoder-decoder network for pixel-wise prediction. The encoder compresses the image to understand context; the decoder rebuilds full resolution; skip connections carry fine detail from encoder to decoder. Ideal for small lesions.

**Q: Why BCE plus Dice?**
BCE judges each pixel independently, which is stable but swamped by the background on rare classes. Dice measures overlap directly, so it copes with imbalance. Together they're the standard medical-segmentation recipe. I learned the hard way to apply Dice only when a class is present in the batch.

**Q: Why AUPR rather than ROC-AUC for lesions?**
Lesion pixels are a tiny fraction of the image. ROC-AUC looks great on such data just by getting the background right; AUPR focuses on how well the rare positives are found. It's also the IDRiD challenge's official metric.

**Q: Why are microaneurysm scores low?**
They're a few pixels wide and easily confused with noise and vessel ends. They're the hardest lesion in every published result. I worked at 1,440 px precisely so they would stay visible.

**About validation and honesty**

**Q: How do you know it isn't overfitting?**
Three layers of evidence:
- A locked test set that was never used for any choice.
- Two external datasets from other countries and cameras, never trained on.
- Cross-validation during training.

ROC-AUC holds up externally (0.963 and 0.937).

**Q: Why is DDR test sensitivity only 71%?**
The cut was fitted on pooled sources, and DDR's test set lands differently. It's a different population. ROC-AUC (0.940) shows the ranking is good; sensitivity depends on where the cut falls for that population. That's why per-site cut-setting is recommended. I also didn't move the cut after seeing the test result, because that would make the test meaningless.

**Q: Isn't revision 2 cheating, since you saw the external results?**
That's why I label it post-hoc, and keep revision 1's first-look numbers in the README. The cause and the fix were found in the selection data, not the test data, but the honest thing is to disclose the order of events.

**Q: Is it ready for real patients?**
No. It's not clinically validated and not a medical device. It would need a prospective clinical study, regulatory approval, sign-in and data protection, and per-site calibration.

**About the system**

**Q: What happens with a blurred photograph?**
The quality gate scores it ungradable. It is never sent to the grader, gets no grade, and the health worker sees a specific reason and is asked to retake it. A safety rule in `fusion.gate()` strips a grade from any ungradable eye regardless of other code.

**Q: How are two eyes combined?**
The worse eye decides. Grade 4 → urgent, 2–3 → review, 0–1 → low, no readable eye → recapture.

**Q: Why not use ChatGPT for the assistant?**
A language model can invent plausible but wrong medical advice. The assistant quotes published guidelines verbatim with citations, so it can't invent anything, and it costs nothing to run.

**Q: Why ONNX?**
It's a portable format. The server runs the models with ONNX Runtime on an ordinary CPU, without PyTorch or a GPU, which suits a cheap deployment. I check the export matches PyTorch before shipping.

**Q: What did the simulation show?**
With realistic staffing the programme keeps up. The stress test shows that if specialists give only an hour a day, referred patients wait months. The bottleneck is specialist time, not the AI. The model's accuracy in it is measured; prevalence is sourced from India's national survey; staffing is assumed and labelled.

**Q: What would you do next?**
- A prospective pilot at a clinic.
- Per-site cut-point calibration.
- A neovascularization detector if annotated data becomes available.
- Sign-in and audit logging.
- Hosting the demo (planned on Azure).

**Q: Why is the review queue not visible to the patient?**
Because the patient isn't a user. The health worker screens, the specialist reviews, the manager plans. An earlier version showed all three as tabs on one page, which was misleading; each role now has its own workspace. A real deployment would enforce this with sign-in and access control, which is listed as future work.

**Q: What is the rollout planner for, and who uses it?**
A district programme manager, before launching screening. It simulates a year of the programme to check whether the specialists can keep up with the referrals the model will generate, using the model's measured sensitivity and specificity. It's a planning tool, not part of screening a patient.

**Q: Why React, and why no UI component library?**
React is the most widely used way to build an interactive page from small components. The app has about twenty components, each with its own CSS, so a library would add weight and a generic look without saving much work. Vite gives instant reloads while developing and a small production build.

**Q: How does the website know what a result looks like?**
`frontend/src/api.ts` declares TypeScript types that mirror the backend's `contract.py`. If a field changes on one side and not the other, the TypeScript build fails, so the website can't silently misread a result.

**Q: Why a light theme only?**
It's a clinical tool used in bright clinics; light pages read like the clinical forms staff already use and print well. The design follows the NHS and GOV.UK systems, which are built and tested for health services. Photographs keep dark frames, because a fundus image reads best on black.

**Q: How did you make the animations without hurting usability?**
They're short, they only confirm something that happened (a page changed, a grade was reached, a step was ticked), and they use browser-native features: View Transitions and scroll-driven CSS. All of them switch off when the user's system asks for reduced motion, and browsers that don't support them just show the final state.

**Q: What was the hardest problem?**
Good answers, all true:
- Training reliably on free Kaggle GPUs (crashes, memory deaths, queues), solved by saving finished folds and resuming.
- Finding why the referral cut over-referred on external data: the training sources disagreed on where the cut should sit.
- Catching the evaluation bug that let test images change the vessel model.

---

## 10. Glossary

| Term | Meaning |
|---|---|
| **Ablation** | Removing one part to measure what it contributes |
| **AdamW** | A popular optimiser that adapts step sizes per weight, with weight decay |
| **APTOS 2019** | A Kaggle dataset of 3,662 graded fundus photographs from India |
| **Augmentation** | Random, label-preserving changes to training images (rotation, mirroring, brightness) so the model generalises |
| **Batch normalisation** | A layer that normalises activations; behaves differently in training and evaluation mode |
| **BM25** | A classic text-search ranking function |
| **CAM / Grad-CAM** | Heatmaps showing which image regions drove a CNN's output |
| **CLAHE** | Contrast Limited Adaptive Histogram Equalisation: region-by-region contrast enhancement |
| **CNN** | Convolutional neural network, the standard architecture for images |
| **Cross-validation** | Rotating which part of the data is held out, so every image gets an honest prediction |
| **DDR** | A large Chinese DR dataset with grades and lesion masks |
| **Encoder / decoder** | The compressing and rebuilding halves of a U-Net |
| **Ensemble** | Several models whose outputs are averaged |
| **Epoch** | One full pass over the training data |
| **External validation** | Testing on data from a different source than training |
| **FIVES** | A dataset of 800 fundus photos with expert vessel masks |
| **Fine-tuning** | Continuing to train a pretrained model on new data |
| **IDRiD** | Indian Diabetic Retinopathy Image Dataset: grades plus pixel-level lesion masks |
| **ImageNet** | A huge general image dataset used for pretraining |
| **Messidor-2** | A French DR dataset; Google published specialist-adjudicated grades for it |
| **Mixed precision** | Training with 16-bit numbers where safe: faster, less memory |
| **ONNX / ONNX Runtime** | A portable model format and the engine that runs it |
| **Ordinal regression** | Predicting an ordered category through one continuous score |
| **Out-of-fold prediction** | A prediction made by a model that never trained on that image |
| **Platt scaling** | Logistic regression that turns a score into a calibrated probability |
| **Post-hoc** | Chosen after seeing results; must be disclosed |
| **RAG** | Retrieval-augmented generation; here retrieval only (extractive) |
| **Referable DR** | Grade 2 or above; needs a specialist |
| **Test-time augmentation (TTA)** | Averaging predictions over transformed copies (here, the mirror image) |
| **Transfer learning** | Reusing a model trained on one task for another |
| **U-Net** | Encoder-decoder segmentation network with skip connections |

---

## 11. Where things live in the code

| Path | What's there |
|---|---|
| `backend/app/main.py` | The API routes (screen, queue, review, report, assistant, simulation) |
| `backend/app/contract.py` | The result contract: every field a result can have |
| `backend/app/services/pipeline.py` | The per-eye order: gate → enhance → grade → explain → lesions → anatomy |
| `backend/app/services/quality.py` | The quality gate |
| `backend/app/services/enhancement.py` | CLAHE enhancement |
| `backend/app/services/classifier.py` | Preprocessing, running the grader, cut points, calibration, score guard |
| `backend/app/services/explain.py` | Grad-CAM without gradients |
| `backend/app/services/lesions.py`, `anatomy.py` | Lesion, vessel and disc models at run time |
| `backend/app/services/fusion.py` | Safety gate and the worse-eye rule |
| `backend/app/services/report.py` | The PDF |
| `backend/app/services/rag.py` | The guidelines assistant |
| `backend/app/services/simulation.py` | The rollout simulation |
| `backend/app/db.py` | SQLite storage and the sorted queue |
| `backend/tests/` | The 113 automated tests |
| `experiments/classification_v2/` | Grader v2 training script and notebook |
| `experiments/lesions/`, `vessels/`, `optic_disc/` | Segmentation training and evaluation |
| `experiments/validation/`, `failures/`, `ablation/` | Every measured result, as JSON |
| `scripts/` | Data downloads, validation runs, cut-point fitting, README generation |
| `frontend/src/api.ts` | Every call to the backend, and the result types mirroring `contract.py` |
| `frontend/src/App.tsx` | The header, the role bar, and which page to show |
| `frontend/src/lib/route.ts`, `lib/roles.ts` | The `#/` addresses with page cross-fades; the three roles' descriptions |
| `frontend/src/styles/tokens.css`, `base.css` | Colours, fonts, sizes and spacing; shared button and loading styles |
| `frontend/src/components/Home.tsx` | The home page and role choice |
| `frontend/src/components/ScreeningWorkspace.tsx`, `ScreeningForm.tsx` | The health worker's page: checklist, form, tips, and the result layout |
| `frontend/src/components/PatientResultView.tsx`, `EyePanel.tsx`, `EyeViewer.tsx`, `VerdictPanel.tsx`, `SeverityLadder.tsx` | Showing a result: each eye, the photo views and overlays, the verdict and 0–4 ladder |
| `frontend/src/components/ReviewQueue.tsx`, `CaseView.tsx`, `ClinicalAssistant.tsx` | The specialist's queue, one case, and the guidelines assistant |
| `frontend/src/components/SimulationTable.tsx` | The rollout planner |
| `docs/progress-log.md` | A dated diary of everything done, and why |

**To run it:** see "Run it" in the README. The model weights download with `gh release download models-v2 --dir matlab/models`.
