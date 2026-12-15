# Demo video: script and recording guide

Target: 2.5 to 3 minutes, 1080p, your voice over the screen. One take per
scene is fine; you cut them together afterwards.

## Tools (all free)

| Job | Tool | Why |
|---|---|---|
| Record the screen and your voice | **OBS Studio** (obsproject.com) | Free, no watermark, records 1080p cleanly |
| Cut scenes, add captions and titles | **Clipchamp** (built into Windows 11: Start, type "Clipchamp") | Free, simple timeline, exports 1080p without a watermark |
| Upload | YouTube (Unlisted) or LinkedIn | Link it from your CV and the README |

### OBS setup (once, 5 minutes)
1. Install OBS. On first launch, accept the auto-configuration wizard and choose
   **Optimise for recording**.
2. Under **Sources**, click **+**, choose **Display Capture**, select your screen.
3. Under **Audio Mixer**, make sure **Mic/Aux** moves when you speak. Mute
   **Desktop Audio** (no notification sounds in the recording).
4. **Settings, Output**: Recording format **mp4**. **Settings, Video**: base and
   output resolution **1920x1080**, 30 fps.
5. Click **Start Recording** / **Stop Recording**. Files land in your Videos folder.

### Before you record
- Close every app except the browser and the terminal. Turn on **Do Not
  Disturb** (Windows: click the clock, bell icon).
- Browser zoom 110% so text is readable; hide the bookmarks bar (Ctrl+Shift+B).
- Start the app (two terminals):

  ```
  cd C:\dev\Drishti-AI\backend
  $env:PYTHONPATH="."; ..\.venv\Scripts\python.exe -m uvicorn app.main:app
  ```
  ```
  cd C:\dev\Drishti-AI\frontend
  npm run dev
  ```
  Open http://localhost:5173.
- Have the demo photographs ready in `C:\dev\Drishti-AI\local-data\demo\`.
- Speak slowly. Rehearse once without recording.

## Scenes

**1. The problem (0:00-0:20)**: screen: README title on GitHub.
> "In rural India, a diabetic patient's eyes are photographed at a health
> centre, but there are very few ophthalmologists to read those photos.
> Drishti-AI checks the photo, grades diabetic retinopathy, shows the evidence,
> and puts the patients who need a specialist at the front of the queue. It
> never replaces the ophthalmologist."

**2. A blurred photo is refused (0:20-0:45)**: **New screening** tab. Type a patient ID. Left eye
`ungradable-defocus.png`, right eye `838c87c63422.png`. Submit.
> "First, a bad photo. The left eye is out of focus, so the system refuses to
> grade it and asks for a recapture. A confident 'no disease' on a blurred
> photo is the most dangerous thing a screening tool can say, so that rule is
> enforced in the backend, not just the screen."

**3. The urgent eye and its evidence (0:45-1:25)**: same result, right eye.
Tick the map layers one at a time (**Lesions**, **Vessels**, **Optic disc**), then point at the attention map beside the photo.
> "The other eye is graded proliferative, urgent. The grade comes from four
> EfficientNet networks averaged together. Here are the haemorrhages and
> exudates a separate segmentation model found, the blood vessels, and the
> optic disc. The heatmap shows what influenced the grade. It is labelled as
> influence, not proof of a lesion."

**4. Referral probability and the report (1:25-1:45)**: point at the
probability, then click **Download report (PDF)**.
> "The referral probability is calibrated, and its error is measured on every
> external dataset. Everything on screen also goes into a printable report."

**5. The specialist's queue (1:45-2:05)**: **Review queue** tab. Open the
urgent case, click **Confirm AI result**.
> "Specialists see the most urgent patients first, and confirm, override or
> ask for a recapture."

**6. The guidelines assistant (2:05-2:20)**: still in that case, scroll to
**Ask the guidelines** and ask "When should a patient with
moderate NPDR be reviewed?"
> "The assistant answers by quoting published Indian guidelines word for word,
> with the citation. There's no language model, so it can't invent advice."

**7. Does it scale? (2:20-2:35)**: **Deployment simulation** tab, point at
scenario D.
> "This simulates a district programme using the model's measured accuracy.
> With two specialists giving an hour a day, the queue overflows, and the
> simulation shows exactly where."

**8. The evidence (2:35-2:55)**: scroll the README's Results tables on GitHub.
> "Every number in the README is generated from a measurement run: tested on
> Indian, French and Chinese datasets it never trained on, misses broken down
> by severity, and an ablation of each component. These are benchmark results,
> not clinical validation, and the README says so."

**9. Close (2:55-3:00)**: GitHub repo page.
> "Drishti-AI. The code, the models and every result are on GitHub."

## In Clipchamp
1. Import the clips, drag them onto the timeline in order, trim the silences.
2. **Captions**: click **Captions**, then **Turn on auto captions** (English).
   Read them through and fix medical words (NPDR, exudates, Grad-CAM).
3. Add a 2-second title card at the start: "Drishti-AI: diabetic retinopathy
   screening and referral".
4. **Export** at 1080p.
