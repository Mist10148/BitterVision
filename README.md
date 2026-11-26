# BitterVision

A camera-based defense system for people who have had enough of witnessing other people's happiness. It detects affection-like gestures and attempts to remove the participants from the video, because apparently, minding our own business wasn't enough.

## Development environment (Windows)

The tested setup uses 64-bit Python 3.12.10 and a CUDA-enabled PyTorch wheel for Windows x64. The working laptop has an NVIDIA RTX 4050 and driver 610.62. The CUDA runtime comes from the PyTorch wheel; a separate CUDA Toolkit installation is not part of these steps. Install packages into the project virtual environment, never the global Python.

From the repository root, create and install the environment with PowerShell:

```powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu132 -r requirements-torch.txt
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The PyTorch packages are pinned separately because they must come from the official CUDA 13.2 wheel index. The remaining pinned packages come from PyPI and include the pose and reconstruction runtime dependencies. `requirements.txt` constrains the CUDA package versions during dependency resolution. These pins target Windows x64 and Python 3.12.10. `.venv` is project-local and ignored by Git.

Download the official MediaPipe Pose Landmarker Lite asset to the ignored `.models` directory:

```powershell
New-Item -ItemType Directory -Force .models | Out-Null
Invoke-WebRequest -Uri 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task' -OutFile '.models\pose_landmarker_lite.task'
Get-FileHash '.models\pose_landmarker_lite.task' -Algorithm SHA256
```

Expected SHA-256: `59929E1D1EE95287735DDD833B19CF4AC46D29BC7AFDDBBF6753C459690D574A`.

You can activate the environment, or avoid PowerShell activation policy by calling its interpreter directly:

```powershell
& .\.venv\Scripts\Activate.ps1
python scripts\check_environment.py opencv
python scripts\check_environment.py numpy
python scripts\check_environment.py pose
python scripts\check_environment.py gpu
```

Direct interpreter form:

```powershell
& .\.venv\Scripts\python.exe scripts\check_environment.py opencv
& .\.venv\Scripts\python.exe scripts\check_environment.py numpy
& .\.venv\Scripts\python.exe scripts\check_environment.py pose
& .\.venv\Scripts\python.exe scripts\check_environment.py gpu
```

The GPU check must report `cuda:0`, print an NVIDIA device name, synchronize, and assert the result `36`; a CPU fallback is a failure. Run the checks separately to identify which component failed. Verify package consistency with:

```powershell
& .\.venv\Scripts\python.exe -m pip check
```

To reproduce the environment without replacing `.venv`, create a second environment and run the same pinned installs and checks:

```powershell
py -3.12 -m venv .venv-repro
& .\.venv-repro\Scripts\python.exe -m pip install --upgrade pip
& .\.venv-repro\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu132 -r requirements-torch.txt
& .\.venv-repro\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv-repro\Scripts\python.exe -m pip check
& .\.venv-repro\Scripts\python.exe scripts\check_environment.py opencv
& .\.venv-repro\Scripts\python.exe scripts\check_environment.py numpy
& .\.venv-repro\Scripts\python.exe scripts\check_environment.py pose
& .\.venv-repro\Scripts\python.exe scripts\check_environment.py gpu
& .\.venv-repro\Scripts\python.exe scripts\check_environment.py inpainting
& .\.venv-repro\Scripts\python.exe -m scripts.reconstruction --smoke
```

The same ignored model assets can be used by both environments. The inpainting checks also require the pinned LaMa source and checkpoint described below.

The November 16, 2026 verification uses `.venv-repro` on this PC. Its original `.venv` contains CPU-only PyTorch and lacks the full runtime. Use the verified interpreter for reconstruction and tests:

```powershell
& .\.venv-repro\Scripts\python.exe scripts\pose_diagnostic.py --index 0 --model lite --reconstruct
& .\.venv-repro\Scripts\python.exe -m unittest discover -s tests -v
```

### Camera check and raw preview

The environment check reads frames without displaying or saving them, then releases the camera. Try each OpenCV index and use its live preview to identify the intended webcam; Windows device names are not mapped to OpenCV indices:

```powershell
& .\.venv\Scripts\python.exe scripts\check_environment.py camera --index 0
& .\.venv\Scripts\python.exe scripts\check_environment.py camera --index 1
```

The probe tests requested sizes 640×480, 1280×720, and 1920×1080 and prints the actual frame dimensions returned. These are tested modes, not a full list of every mode advertised by the camera.

Launch the raw preview for camera index 0 from the repository root:

```powershell
& .\.venv\Scripts\python.exe scripts\preview.py --index 0
```

Index 0 opened with DirectShow during the November 6, 2026 local check, and the preview returned 640×480 frames at its default size. This identifies a working index, not its Windows device name. If the live view shows the other camera, quit and relaunch with `--index 1`.

The preview opens only the requested index, trying Media Foundation before DirectShow (on the November 26 test camera DirectShow delivered 10 fps and Media Foundation 30 fps at 640×480), and displays the actual source-sized frame without mirroring. It draws diagnostics on a display copy, leaving the source pixels unchanged for later coordinate mapping. The overlay shows a sequence number, actual width × height, and `APP READ` time. That time is measured with Python's monotonic `perf_counter_ns()` immediately after each camera read returns and is displayed as seconds since the preview started. Camera or driver buffering can delay delivery before that read returns; the time is not sensor exposure time, dropped-sensor-frame evidence, or end-to-end latency. The console summary reports successful reads, the last frame size, elapsed monotonic time from preview start to the last successful read, and the resulting observed preview-loop FPS.

For a short two-person baseline interval, note the displayed sequence number and `APP READ` time at the start and end. Count successful reads as `end sequence - start sequence`, and divide by the time difference for the interval FPS; also note any visible stalls or read failures. This keeps the frame-count and interval boundaries consistent without saving footage.

Press **q**, close the preview window, or press **Ctrl+C** in the launching console to exit. The capture is released and the window is closed; no frames are recorded or uploaded. Open/read/display errors include the index and a recovery hint. If OpenCV cannot open the camera, it may not distinguish an unavailable index, another app holding the camera, or Windows camera permission. Check the index with the probe above, close other camera apps, allow desktop-app camera access in Windows Settings, and retry. A backend may open while busy but then fail to deliver a frame; the preview reports that read failure too.

### Pose and mask diagnostic (Task 1.4)

Launch the opt-in diagnostic with the same camera index used for the raw preview:

```powershell
& .\.venv\Scripts\python.exe scripts\pose_diagnostic.py --index 0 --model lite
```

It reuses the raw preview's Media-Foundation-then-DirectShow camera opening behavior. It runs MediaPipe Tasks Pose Landmarker 1.2.2 on CPU in VIDEO mode with `num_poses=3`, segmentation masks enabled, and detection, presence, and tracking confidence values of 0.5. The default asset is the official Pose Landmarker Lite float16 v1 bundle at [Google's model URL](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task). Its SHA-256 is `59929E1D1EE95287735DDD833B19CF4AC46D29BC7AFDDBBF6753C459690D574A`. The linked [BlazePose GHUM model card](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20BlazePose%20GHUM%203D.pdf) lists Apache-2.0 terms and says multiple people are out of scope. The MediaPipe SDK has its own [Apache-2.0 license](https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE). These are separate references; three-pose capacity is measured empirically and is not a guarantee of multi-person performance.

The 2×2 window shows the unmirrored source frame with pose landmarks, then up to three per-result-slot mask overlays on copies of that same frame. The overlay uses mask probabilities as a heatmap whose opacity follows probability; no binary threshold or mask cleanup is applied. The header reports the actual pose/mask counts, source dimensions, frame sequence, application read time, timing warm-up, and active interval. Slots and colors are frame-local labels, not persistent identities. Empty, missing, mismatched, invalid, or differently sized masks show a cleared placeholder instead of a stale or unaligned overlay. If the composed window exceeds 1200×760, it is uniformly downscaled for display after all source-aligned drawing; inference and overlay coordinates remain at source size.

Landmarks with visibility below 0.5 are drawn red and labeled with their MediaPipe landmark index; this is a review cue and does not filter poses or masks. The index order is: nose; left eye inner/eye/outer; right eye inner/eye/outer; left/right ear; left/right mouth corner; left/right shoulder; left/right elbow; left/right wrist; left/right pinky, index knuckle, and thumb knuckle; left/right hip; left/right knee; left/right ankle; left/right heel; left/right foot index.

Press **1** for apart, **2** approaching, **3** hugging, **4** separating, **5** crossing, or **6** bystander visible. Scenarios 1–5 expect two people; scenario 6 expects three. Press **0** to close the active interval; choosing a different scenario closes the current interval and starts the next on the following frame. The console reports the frame/read-time range, pose and mask count distributions, frames matching the expected pose count, and inference and complete diagnostic-loop timing distributions separately. The first 30 frames are marked as warm-up and excluded from timing summaries. Loop time includes the camera read and display iteration; neither clock measures sensor exposure or camera-buffer latency. Press **q**, close the window, or press **Ctrl+C** to exit and release the model and camera.

Still capture is off by default and the diagnostic never records video. Obtain consent from every visible person, including a bystander, before starting with `--save-stills` or pressing **s**. That key saves only the currently annotated diagnostic still under the Git-ignored `captures/task14/` directory. Keep those stills private and do not upload or commit them. Without consented stills, record findings by frame number and application read time in [the Task 1.4 test report](docs/TEST_REPORT.md).

Compare Full only if Lite visibly misses an expected person in at least three frames covering 10% or more of a marked hug interval, or the same mask spill onto a visible bystander is annotated in at least three frames. If that trigger occurs, obtain the official Full float16 v1 bundle from [Google](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task), verify and record its SHA-256 and model-card terms, then run:

```powershell
Invoke-WebRequest -Uri 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task' -OutFile '.models\pose_landmarker_full.task'
Get-FileHash '.models\pose_landmarker_full.task' -Algorithm SHA256
& .\.venv\Scripts\python.exe scripts\pose_diagnostic.py --index 0 --model full
```

Use the same camera framing and scene, and record any difference if the exact same consented input is unavailable. A Full-model run has not yet been performed.

### Participant tracking diagnostic (Task 2.1)

Enable conservative participant tracking in the existing diagnostic:

```powershell
& .\.venv\Scripts\python.exe scripts\pose_diagnostic.py --index 0 --model lite --tracking
```

Persistent `ID` labels belong to current-frame observations, not MediaPipe result slots. `new` means a newly allocated track, `matched` means an unambiguous association, `ambiguous` means no identity is assigned, and `unavailable` means torso evidence is unusable. The header shows ambiguous/unavailable observations and temporarily lost tracks. A missing or invalid mask is cleared rather than borrowed from an earlier frame. Omit `--tracking` to use the original diagnostic.

The tracker carries the original read time, dimensions, scene generation, and identity coordinate transform with the observations. Its thresholds are provisional: conservative matching may interrupt identities during overlap or allocate new IDs after a loss. It does not implement hug detection or covering. No live crossing, occlusion, or bystander reliability is claimed. Scenario keys 1–6, interval summaries, exit controls, and consent-gated still capture work as before; tracking does not enable saving.

Run automated checks without opening a camera:

```powershell
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

See [the tracking contract](docs/TECHNICAL.md) and [Task 2.1 evidence](docs/TEST_REPORT.md).

### Hug-evidence diagnostic (Task 2.2)

Show provisional hug-like evidence for every reliable tracked pair:

```powershell
& .\.venv\Scripts\python.exe scripts\pose_diagnostic.py --index 0 --model lite --hug-evidence
```

`--hug-evidence` automatically enables tracking. The panel below the existing dashboard shows each pair's `pass`, `fail`, or `unavailable` status, normalized proximity (`P`), arm distance (`A`), movement change (`M`), reasons, and contributing wrist/forearm features. Fewer than two eligible tracks produces an explicit unavailable explanation. Three eligible people produce three independent pairs; this mode does not select a pair.

Defaults are torso distance <=1.5 mean torso lengths, wrist/forearm-to-other-torso distance <=0.5 mean torso lengths, and normalized torso-distance increase <=0.25 over a 0.5-second window. Movement needs fresh same-pair history; ambiguity, loss, new identities, scene changes, and observation gaps over 0.2 seconds restart that history. Lost tracks do not supply evidence. These thresholds are configurable through `HugEvidenceConfig` and remain uncalibrated.

A passing row means current supporting evidence, not a confirmed hug. Persistence timers and pair locking belong to Task 2.3. No cover or reconstruction is triggered. Existing keys, interval timing, and consent-gated still capture are retained; this flag does not enable saving. Omit it to retain the ordinary/tracking-only diagnostic. Real-clip comparison, calibration, and live validation remain pending. See [technical definitions](docs/TECHNICAL.md) and [test evidence](docs/TEST_REPORT.md).

### Timed interaction diagnostic (Task 2.3)

Run the timestamp-based state machine with tracking and hug evidence enabled automatically:

```powershell
& .\.venv\Scripts\python.exe scripts\pose_diagnostic.py --index 0 --model lite --interaction
```

Interaction mode starts enabled. Press **d** to toggle it or **r** to reset; each action applies to the next processed frame and clears movement-evidence history. Existing scenario keys 1–6, 0, s, and q retain their behavior. Saving still requires `--save-stills` and consent; the interaction flag enables no recording or automatic saving.

The added panel shows `DISABLED`, `IDLE`, `CANDIDATE`, `CONFIRMED`, or `RELEASING`, the active pair, observed qualifying duration/progress, identity trust, generation, and transition reason. A confirmation prints once with pair IDs and frame/read-time reference. Multiple passing pairs leave an idle machine waiting for one pair; an existing candidate and confirmed pair retain their identities.

Provisional defaults are 1.5 seconds of observed qualifying evidence, a maximum 0.2-second observation gap, a 0.2-second unavailable-evidence tolerance, and a 0.5-second release delay. Missing time does not accumulate candidate duration. Reset, mode-off, scene changes, and completed release invalidate old interaction generations. Identity uncertainty is exposed immediately; no stale masks are supplied. See [the full timing contract](docs/TECHNICAL.md).

These thresholds remain **uncalibrated**. Automated checks do not establish real hug accuracy. This diagnostic produces states/events only; covering and reconstruction are later tasks. Omit `--interaction` to retain the previous diagnostic modes. Live participant validation and human review remain pending.

### Selected-participant cover diagnostic (Task 2.4)

```powershell
& .\.venv\Scripts\python.exe scripts\pose_diagnostic.py --index 0 --model lite --cover
```

`--cover` automatically enables tracking, hug evidence, and timed interaction processing. The equal-scale original and covered views use the same source frame above the existing diagnostic panels. Labels and **EMOTIONAL THREAT DETECTED** appear in a separate strip; the source images contain no added text. Covering begins on the confirmation frame without inpainting. Press **d** to toggle mode or **r** to reset on the next frame. Existing scenario, exit, and consent-gated still keys retain their behavior; saving remains disabled by default.

Only the confirmed pair's current trusted silhouettes are covered, including trusted frames during release. A missing selected silhouette gives `PARTIAL` coverage of the remaining usable silhouette; two missing silhouettes or uncertain identities give `UNAVAILABLE` and an unchanged image. Current non-selected silhouettes, including unassigned observations, are protected with an edge guard. An unavailable non-selected silhouette suppresses the whole cover for that frame. Clipping against a bystander is labeled partial; fully blocked coverage is unavailable. Overlapping or incorrect model masks can still prevent useful covering, and protection does not establish real-world identity accuracy.

`CoverConfig` defaults are probability threshold 0.5, removal of components smaller than 16 pixels, filling enclosed holes up to 64 pixels, 2-pixel dilation, and 2-pixel outer feathering at 640×480. Areas scale with source area; radii scale with the smaller dimension ratio, rounded to at least one pixel. These are **provisional, uncalibrated defaults**. Interiors are opaque black, outside-effect pixels remain exact, and no mask history is accumulated. No reconstruction or cache runs in this mode.

Task 2.4 coding is complete; live validation and human review remain pending. For the operator handoff, see the Task 2.4 checklist in [the test report](docs/TEST_REPORT.md). Automated checks use synthetic images and mocked capture/model inputs only.

### Operator interface (Task 2.5)

```powershell
& .\.venv\Scripts\python.exe scripts\pose_diagnostic.py --index 0 --model lite --operator
```

Operator mode automatically enables the full detection/cover pipeline. It starts with Single Defense Mode **on**, **Standard** sensitivity, and debug **off**. The main view shows equal-scale original/filtered images from the same frame, persistent labels, readable interaction/coverage status, and visible controls. `--operator` takes presentation precedence when combined with diagnostic flags. Reconstruction is not connected; this mode displays the immediate black cover only.

| Control | Action |
| --- | --- |
| d | Toggle Single Defense Mode on the next frame |
| r | Reset interaction/evidence on the next frame; retain mode, sensitivity, and track IDs |
| [ / ] | Decrease/increase sensitivity; synchronized with the three-position trackbar |
| g | Toggle a separate diagnostic window with landmarks, masks, IDs, and evidence/timing details; also shows frame/pair, preset distances, and timing lines in the operator footer |
| q / Esc / main-window close | Exit and release camera/model/windows |
| 1–6 / 0 | Mark / end the existing diagnostic scenario intervals |
| s | Save the operator comparison/status still only with `--save-stills` and consent from everyone visible |

Closing only the debug window hides diagnostics and keeps the operator view running. Saving remains off by default; no video is recorded. Preset changes clear active interaction/covering and evidence history on the next processed frame, requiring fresh confirmation. Reset retains current settings; there is no reconstruction cache or background state yet.

| Provisional sensitivity | Maximum torso distance | Maximum arm distance |
| --- | ---: | ---: |
| Low | 1.25 | 0.40 |
| Standard | 1.50 | 0.50 |
| High | 1.75 | 0.60 |

Distances are normalized by mean pair torso length. Higher values allow farther-apart geometry; confidence, identity, movement, persistence, gap, release, and masking safeguards stay fixed. All presets are **uncalibrated**; automated threshold checks do not establish real hug accuracy or an empirically tested operating range.

Performance labels report distinct processed submissions per second over a rolling two-second window, the latest completed application-read-to-display-submission age, and the latest confirmation-to-first-visible-cover submission delay. Samples include OpenCV event pumping but exclude unknown sensor buffering and physical screen presentation; they are not raw camera FPS or sensor-to-screen latency. Confirmation duration is separate. Startup/unavailable measurements show `N/A`; delay can remain unavailable until a safe cover exists. Console summaries report up to the last 120 age/delay samples with p95.

#### Qt dashboard (optional)

A PySide6 desktop dashboard can replace the OpenCV operator window. The OpenCV processing loop is unchanged and runs on a worker thread; the dashboard only presents its state and sends the same keys.

```powershell
& .\.venv\Scripts\python.exe -m pip install -r requirements-ui.txt
& .\.venv\Scripts\python.exe scripts\pose_diagnostic.py --index 0 --model lite --operator --ui qt
```

It shows the original and filtered feeds side by side at their true aspect ratio, a compact status line, buttons for every control above (defense, reset, sensitivity, scenario intervals, consented stills, diagnostics, camera reopen with `--reconstruct`), telemetry cards, and collapsible advanced details and console log. All keyboard shortcuts work unchanged. **F11** toggles presentation mode (fullscreen feeds, sidebar hidden); in presentation mode **Esc** first leaves fullscreen, otherwise it exits as before. Telemetry cards show only values the backend measures and read `N/A` until samples exist. There is no per-person tracking-confidence score, so the Tracking card shows tracker statuses and the visibility card shows mean MediaPipe landmark visibility. Calibration always reads *Uncalibrated*. If no fresh processed frame arrives for one second, the feeds are labelled as showing the last processed frame. Without `--ui qt`, the OpenCV window is used exactly as before.

The dashboard is styled as a gothic Victorian circus. An engraved BITTERVISION marquee sits between a status ticket and the **Calm the Circus** / **Showtime (F11)** tickets. Below it, an announcement plaque sits above a velvet-curtained proscenium where *Act I · The Original Reality* and *Act II · The BitterVision* play side by side. The feeds are never stretched, and no decoration is drawn over them.

The right-hand booth (about a quarter of the width) holds the action tickets, the sensitivity tickets, a brass Love-O-Meter gauge and a collapsible *Backstage Access* section. Each action ticket shows its key on a tear-off stub: *Abandon All Hope D*, *Wipe the Slate R*, *Backstage Pass G*, *Souvenir Photo S*, *Reopen Camera C*, *Inspect I* and *Abandon the Show Q*. Each also has a plain-language tooltip and can be reached with Tab.

- **Sensitivity:** *Slightly Bitter* (Low), *Chronically Single* (Standard) and *Certified Hater* (High), with the real thresholds printed underneath.
- **Love-O-Meter:** its needle shows the real hug-confirmation progress. The zone names (*Blissfully Unaware* … *Tragically Romantic*) are decoration only.
- **Backstage Access:** rehearsal acts (*Begin Act* / *End Act 0*), backstage numbers, the reconstruction snapshot and the logbook. Reconstruction snapshots appear there instead of in a pop-up window. **F9** or **Hide Booth** collapses the booth to give the stage more room.
- **Footer:** shows the camera, model, measured preview FPS (from frames actually presented, otherwise N/A), capture size, processed rate, tracking state and reconstruction state.

Every plaque message comes from one mapping, `announce()` in `scripts/qt_stage.py`:

| Backend state | Plaque headline |
| --- | --- |
| Normal | *DIGNITY SECURED* |
| Candidate | *A SUSPICIOUS AFFAIR*, with a hug-timer bar |
| A new, counted confirmation event | *ROMANCE DETECTED*, with a **Dismiss** button |
| Confirmed hug, cover on | *REALITY HAS BEEN CORRECTED* |
| Confirmed hug, cover failed | *THE CURTAIN IS STUCK* |
| Tracking reports the participants lost | *THE PERFORMERS HAVE VANISHED* |

Dismissing an alert only hides it; the cover and monitoring continue. The damage counter and survival clock count backend confirmation events, each once. **Calm the Circus** stops the decorative animation (bulbs, pulses, needle easing and the sub-second curtain reveal), and **Unleash the Circus** turns it back on. It starts calm when Windows *Show animations* is off. Windows shorter than 900 px switch the booth to a compact two-column layout.

The fonts in `assets/fonts` are [Rye](assets/fonts/OFL-Rye.txt) for the wordmark and [Cinzel](assets/fonts/OFL-Cinzel.txt) for headings and tickets. Both are under the SIL Open Font License 1.1, and the licence texts sit next to the `.ttf` files. Body text uses Segoe UI and figures use Cascadia Mono or Consolas. If a bundled font fails to load, the dashboard falls back to Georgia. All decoration (curtains, swags, frames, the gauge) is painted in code and cached per window size, so there are no image assets.

**Task 2.5 coding complete; live operator validation, calibration, and human review pending.** See the [operator handoff](docs/TEST_REPORT.md) before claiming hardware performance or team-member usability.

### Asynchronous reconstruction snapshots (Task 2.6)

```powershell
& .\.venv\Scripts\python.exe scripts\pose_diagnostic.py --index 0 --model lite --reconstruct
```

`--reconstruct` enables operator mode with separate local spawned perception and reconstruction processes. Each worker retains one active input, one replaceable newest pending input, and one completion. MediaPipe runs once per submitted source in CPU VIDEO mode. Accepted perception includes its original frame, landmarks, masks, and read timestamp. Both comparison panels and the selected effect use that same source. The live view uses accepted cached reconstruction where valid and current cover elsewhere. Trusted current targets request new uncovered regions as needed. Model loading, inference, serialization, and transfers run outside the UI loop. Reconstruction defaults to a 320-pixel long side, aspect-preserving padding, float32, and CUDA only.

The display reports partial coverage, reconstructing, or reconstruction unavailable as appropriate. **PEACE RESTORED** requires a trusted active interaction, complete selected-pair coverage, a nonempty target, and valid reconstruction for every target pixel. Press **i** to open or close the optional source/result inspector. It starts closed, reuses its window for later results, and stays closed after dismissal until reopened. It shows the originating frame, pair, generation, and timings; it is not a live view or recovered ground truth. The **g** diagnostics toggle remains independent. Uncovered target pixels retain black cover, and pixels outside the current effect remain live.

Reset, mode-off, sensitivity/scene changes, interaction termination, and identity uncertainty discard pending work and visible snapshots; obsolete active work may finish but its result/error is rejected. Timeout or failure leaves covering usable. Fix the setup and press **r**, then reconfirm, to retry. Current inference failures remain latched across later interactions, mode/sensitivity changes, and camera recovery until explicit reset. The active timeout is 120 seconds including worker startup/loading; reported total time also includes queue waiting. Shutdown has a two-second worker cleanup budget and reports cleanup failures.

The in-memory cache retains generated pixels across mode-off and later interactions in the same scene, but applies them only to the current safe target. Press **r** after moving the camera or changing the scene. Reset advances scene generation, clears the cache and associations, and rejects pre-reset work. A reopened camera starts empty. The cache assumes a mostly static scene; changing light, screens, shadows, or other moving background content can make it stale. Automatic scene-change detection, edge calibration, and transition blending remain future work.

During perception startup, the window shows a waiting screen. Between results it redraws the last aligned comparison for up to the provisional 1,000 ms application-read age limit, then clears it and invalidates interaction work. Old, duplicate, out-of-order, or wrong-scene observations cannot drive the effect. Controls remain active while perception runs. Mode and sensitivity changes invalidate old work while retaining same-scene cache. Perception failure is visible and requires **r** to retry. Each worker has a 120-second startup/inference timeout and a two-second shutdown budget.

In reconstruction mode, camera-open/read failure shows **CAMERA UNAVAILABLE** while controls stay active. Press **c** to make one reopen attempt at the configured index, using the documented Media Foundation/DirectShow backend order. You can also use **c** to reopen an active camera. Recovery releases the old capture, advances scene generation, clears cache and interaction state, and rejects old work even when the new source dimensions match. Frame IDs and read timestamps keep increasing. Press **r** after physical camera adjustment or a material scene/lighting change; **r** resets background and retries inference, while **c** recovers the camera connection. Native open/read calls still depend on the camera driver.

Workers confirm process exit before replacement, escalating termination when necessary. If an old inference process remains alive, further inference stays blocked, including after reset, until exit can be confirmed. Cover/status controls remain available. Camera recovery and automatic dimension changes preserve inference failure latches. Out-of-memory recovery uses the same explicit-reset path. The software recovery checks include injected failures and synthetic lighting/moving-background changes; physical camera reconnection and scene trials remain pending.

The added footer and exit summary count captured frames, distinct processed results, replaced waiting frames, stale observations/expired comparisons, and worker-discarded results. Redraws do not increment processed rate or timing samples. In reconstruction mode, scenario intervals count accepted source frames captured after the scenario key. Inference timing comes from the perception process; diagnostic-loop timing measures the main-thread capture/composition/display iteration. Application-read timing excludes sensor buffering and physical screen latency.

For the Task 3.3 live trial, secure the camera and start with two consenting participants visible. Press **1** while apart, **2** while approaching, **3** for a sustained hug and slight sideways movement, **4** for separation, then **3** again for an interaction elsewhere. Use **6** while a consenting bystander is visible. Record frame/time notes for cover, reconstruction, newly uncovered areas, vacated positions, bystander preservation, responsiveness, and status changes. Press **0** to finish an interval and **q** to exit. Saving remains disabled unless explicitly enabled with `--save-stills`.

Run a camera-free synthetic request through the real CUDA worker without saving media:

```powershell
& .\.venv\Scripts\python.exe -m scripts.reconstruction --smoke
```

The smoke command prints request/frame/generation identifiers, status, dimensions, and total/adapter timing; errors return exit code 1. `--timeout` can adjust its timeout. The live worker also exposes timeout/size through `ReconstructionConfig` for code-level configuration.

**November 15, 2026 update:** The CUDA worker smoke and repeated synthetic requests passed on the RTX 4050. Results are restored to source size with a conservative generated-region mask; the preview remains a snapshot. Model load and one synthetic warm-up occur once per process. Total latency includes snapshot copying and parent validation; adapter time covers preprocessing through model-output conversion. See [the test report](docs/TEST_REPORT.md). Live participant quality and human review remain pending.

### Boundary calibration and stability comparison (Task 3.4)

The reconstruction controller now requests the protected outward feather band along with the opaque target. Accepted generated pixels blend with the current source through that alpha, while the interior remains fully replaced. Missing generated support retains cover. Reconstruction status accounts for the whole effect, including the feather band. Existing accepted pixels remain fixed on overlap.

Run the explicit local capture tool after obtaining consent from everyone visible:

```powershell
& .\.venv-repro\Scripts\python.exe -m scripts.boundary_calibration capture --index 0 --width 640 --height 480
```

The preview labels tracked IDs. Use **[ / ]** to select the intended pair and press **c** to start a 12-second recording sampled at up to 10 accepted frames per second. Keep the camera fixed, hold the pose briefly, move slightly, expose narrow gaps, and separate. Include a consenting bystander and background lines, textures, and shadows where possible. Selected identities must be reliable to begin. Uncertain identities and unavailable bystander silhouettes still suppress the effect during replay. Press **q** to exit early and retain the partial recording.

Sources are lossless PNGs, masks are float32 NumPy archives, and frame/track metadata is in a versioned `session.json` under ignored `outputs/task34/`. Saving begins only after **c**. The tool prints the session path. Participant media and generated comparisons stay private on this PC for your local review. Manual calibration activation is labeled explicitly; it does not establish hug detection accuracy.

Use the printed session directory for each stage. Replay uses the same recorded observations and at most 20 uniformly sampled source frames, with a 15-minute limit per invocation:

```powershell
& .\.venv-repro\Scripts\python.exe -m scripts.boundary_calibration replay --session outputs/task34/SESSION --stage dilation
& .\.venv-repro\Scripts\python.exe -m scripts.boundary_calibration review --report outputs/task34/SESSION/replays/RUN/report.json
```

The dilation stage compares 1/2/3 with feather 2. In the local review, **a / d** moves between frames, **Space** toggles cover/result, **t** demonstrates the direct switch from cover after a short pause, and **1 / 2 / 3** records your selected variant. Review outlines, detail loss, narrow gaps, bystanders, joins, and synthesized scene structure. Selection records a preference; written observations are still needed to justify calibrated settings.

Then compare feather 1/2/3 at the selected dilation, followed by cached versus independent per-frame generation. Substitute the selected values below and review each printed report:

```powershell
& .\.venv-repro\Scripts\python.exe -m scripts.boundary_calibration replay --session outputs/task34/SESSION --stage feather --dilation 2
& .\.venv-repro\Scripts\python.exe -m scripts.boundary_calibration replay --session outputs/task34/SESSION --stage compare --dilation 2 --feather 2
& .\.venv-repro\Scripts\python.exe scripts/pose_diagnostic.py --index 0 --model lite --reconstruct --dilation 2 --feather 2
```

Reports retain source indices, settings, provenance, request counts, adapter/total timing, GPU memory samples, masks, outputs, and shared generated-interior pixel changes. The first request includes cold worker/model startup; compare adapter work and request counts separately from that startup. Shared-interior differences are a stability proxy influenced by context and mask changes, with no hidden-background ground truth. Replay is offline and does not measure live latency. Repeat the selected settings at a second actual camera resolution when supported. The direct switch remains the default; a timed reveal is conditional on an observed need and successful review.

### Pipeline measurements (Task 3.6)

Run the software benchmark without opening a camera:

```powershell
& .\.venv-repro\Scripts\python.exe -m scripts.benchmark_pipeline --mode suite
```

The suite runs sequentially: a 30-second real-MediaPipe synthetic control,
60-second controlled-observation comparisons at 256/320/512, a 10-minute
320-pixel recovery soak, and an isolated FP16 compatibility probe. Controlled
observations bypass pose estimation and use constructed masks; they exercise
the real tracker, interaction rules, composition, spawned CUDA generator, and
native OpenCV previews. They cannot establish participant detection or image
quality. Keep the windows open until the suite exits; q ends a case early.
Use `--mode controlled --seconds 60 --long-side 320` for a shorter case, or
`--headless` for an explicitly labeled display-submission proxy.
Use `--mode controlled --seconds 90 --faults` for a separate injected-error check;
success requires the error, explicit scripted reset, and a fresh accepted result.

Each case writes numeric `events.jsonl` and `summary.json` under a unique ignored
`outputs/task36/` directory. Reports include full-run histogram percentiles,
distinct processed rate, application frame age, cover/reconstruction delays,
worker counters, queue bounds, 30-second windows, and GPU memory. Cold startup
is included and reported separately from resident work. No frames are saved.
For a separately arranged live trial, add `--metrics-output outputs/MY_NEW_RUN`
to the normal `pose_diagnostic.py --reconstruct` command. That directory must
not already exist. `--long-side` changes reconstruction cost; 320 and FP32 remain
the defaults pending representative quality review. Application timing excludes
sensor buffering and physical display latency. Telemetry reports primary and masked
second-pass inference separately; the second-pass distribution only includes frames
on which that pass ran. See [measured results and open
validation](docs/TEST_REPORT.md).

### Integrated participant validation (Task 3.7)

This uses the normal detector and CUDA reconstruction. It does not manually
activate a selected pair. Confirm consent from all three people before launch,
keep the camera fixed, and put the pair in view before startup to check the
no-empty-scene requirement. Replace the example distances and descriptions with
your actual setup:

```powershell
& .\.venv-repro\Scripts\python.exe -m scripts.integrated_validation capture --session S01 --split tuning --near-metres 2 --far-metres 3 --lighting "actual room lighting" --clothing "P01 dark top; P02 light top; P03 patterned top" --consent-confirmed --startup-people-visible
```

The printed directory is private under ignored `outputs/task37/`. Source Git
revision, dirty state, runtime fingerprint, settings, original frames and aligned
comparisons are retained locally. **v** starts/stops a clip; **n** advances the
scenario while stopped. Saving is off in preview. Each clip stops at 60 seconds;
the session has a 20-minute limit. Stop each clip with v before q: exiting during
recording preserves an incomplete clip. Existing d/r/c controls remain active.

Each session has five positive scenarios (near/far frontal, angled, movement,
occlusion/bystander) and ten negatives (close standing at two angles, crossing,
walking past, two brief hugs, handshake, high-five, solo, ordinary arm movement).
Hold sustained hugs long enough to observe cold reconstruction, aiming for
20 seconds if comfortable. Brief hugs should be under 0.75 seconds. Separate
for at least two seconds and wait for the searching state before
starting each primary clip; begin recording before the annotated action. Keep
mode enabled for primary cases. Reserve mode toggles and injected failures for
their auxiliary cases.
Use the measured near/far marks and approximately
45 degrees for the angled case; record actual framing and conditions rather than
claiming an established supported envelope.

Additional scenarios cover separation/re-entry and a new-location hug, partial
replacement/reset, mode-off during inference, model failure/recovery, and camera
reopen. In the failure scenario only, f arms a single injected failure on the
next actual job. If cache already satisfies the mask, press r to request new
work. After unavailable status appears, r explicitly retries. No actual memory
exhaustion is induced. Keep the third person separable and verify their pixels
remain live; record ambiguity or failures. Physical camera/lighting outcomes
must be observed rather than inferred from synthetic tests.

Review every recorded clip locally. Substitute the printed session path and
actual reviewer identifier:

```powershell
& .\.venv-repro\Scripts\python.exe -m scripts.integrated_validation review --session outputs/task37/SESSION --clip C001 --reviewer "team reviewer" --notes "actual observations"
& .\.venv-repro\Scripts\python.exe -m scripts.integrated_validation report --session outputs/task37/SESSION --export --freeze
```

Review keys: a/d step, j/k skip ten samples, Space play, t switch source/output,
i/o mark the annotated event's beginning/end, 1/2/3 choose pass/fail/unmeasured,
y save, q cancel. Annotation describes observed ground truth, not the detector's
response. Inspect identity, bystander preservation, outlines/gaps, movement,
vacated positions, partial status, generated joins, separation and recovery.
Failure observations should include the displayed frame number. No assistant
image inspection or external media upload is required.

Unreviewed, incomplete and unmeasured clips do not enter event counts. Report
failures too; counts and denominators stay separate by tuning/evaluation split.
The freeze requires all 15 primary tuning scenarios reviewed at the same setting.
It records settings for independent evaluation and does not approve quality.
After fixes or tuning, repeat affected checks and collect a complete primary set
at the chosen setting before freezing. Report/export can run without --freeze
to inspect partial results.

Run S02 with `--split evaluation --frozen-session outputs/task37/TUNING_SESSION`
and updated lighting/clothing descriptions, retaining other capture arguments.
Keep the application running for at least ten minutes, including controls and
recording pauses. Changing frozen settings or runtime requires new tuning and
evaluation evidence. If evaluation reveals a defect, preserve that failure,
fix using tuning evidence, and record a new evaluation session.

Recording samples at up to 10 Hz use a background writer with two waiting items.
Dated raw captures are sampled independently; every saved comparison also retains
its exact original source PNG through `paired_source_path` in `frames.jsonl`.
Dropped recording samples are counted; performance uses full-rate numeric
application events, including recording overhead. AVI exports resample timestamps
for review and never establish throughput. Sensor and physical display delay
remain outside the timing boundary. Media stays on this PC until the team
manually deletes it; keep footage out of Git and external tools.

### LaMa checkpoint and inpainting experiment (Task 1.5)

The Task 1.2 import probe failed on November 6, 2026 with `ModuleNotFoundError: No module named 'albumentations'`. Its `bin/predict.py` also explicitly selects CPU and imports the research prediction/training-data stack. Task 1.5 instead loads only the upstream FFC generator architecture from the pinned source checkout and the generator weights from the checkpoint. This uses the existing `.venv` packages and does not install the legacy LaMa requirements or a second OpenCV provider. The old import failure remains in the [Task 1.2 checklist evidence](docs/PHASETASK.md).

The selected checkpoint archive is `smartywu/big-lama` at immutable revision `05cb2be7f8dbe6ca7c6e78f4fc827a4b2baaa4a`, linked by the [upstream LaMa inference instructions](https://github.com/advimman/lama/blob/786f5936b27fb3dacd2b1ad799e4de968ea697e7/README.md#inference). It is hosted by the community account `smartywu`; the repository README says it hosts the model for easier community download. The host README declares Apache-2.0 and credits the original LaMa authors. This is the host's claim; it is not independently confirmed as the checkpoint's upstream license. The archive contains no separate license file, so checkpoint terms and redistribution provenance still need human review. The LaMa source code has its own [Apache-2.0 license](https://github.com/advimman/lama/blob/786f5936b27fb3dacd2b1ad799e4de968ea697e7/LICENSE), which does not establish the checkpoint's terms. No conversion/export is used.

The tested archive SHA-256 is `F1B358CA24093B93A106183B98A3DEA6E8ED09F3B43EA7251EB2C81E7B4575F6`; the extracted `best.ckpt` SHA-256 is `FCCB7ADFFD53EC0974EE5503C3731C2C2F1E7E07856FD9228CDCC0B46FD5D423`. Acquire and verify the archive and pinned source from the repository root:

```powershell
Set-Location -LiteralPath 'D:\Vscode Projects\BitterVision'
New-Item -ItemType Directory -Force .models | Out-Null
if (-not (Test-Path -LiteralPath '.models\big-lama.zip')) {
    Invoke-WebRequest -Uri 'https://huggingface.co/smartywu/big-lama/resolve/05cb2be7f8dbe6ca7c6e78f4fc827a4b2baaa4a/big-lama.zip?download=true' -OutFile '.models\big-lama.zip'
}
$archiveHash = (Get-FileHash -LiteralPath '.models\big-lama.zip' -Algorithm SHA256).Hash
if ($archiveHash -ne 'F1B358CA24093B93A106183B98A3DEA6E8ED09F3B43EA7251EB2C81E7B4575F6') { throw "Big-LaMa archive SHA-256 mismatch: $archiveHash" }
if (-not (Test-Path -LiteralPath '.models\big-lama\models\best.ckpt')) {
    Expand-Archive -LiteralPath '.models\big-lama.zip' -DestinationPath '.models'
}
$checkpointHash = (Get-FileHash -LiteralPath '.models\big-lama\models\best.ckpt' -Algorithm SHA256).Hash
if ($checkpointHash -ne 'FCCB7ADFFD53EC0974EE5503C3731C2C2F1E7E07856FD9228CDCC0B46FD5D423') { throw "Big-LaMa checkpoint SHA-256 mismatch: $checkpointHash" }
if (-not (Test-Path -LiteralPath '.models\lama-source\.git')) {
    git clone https://github.com/advimman/lama.git .models/lama-source
}
git -C .models/lama-source checkout 786f5936b27fb3dacd2b1ad799e4de968ea697e7
```

Install both requirements files using the setup commands above to obtain PyTorch/CUDA, OpenCV, NumPy, Pillow, OmegaConf, Kornia, PyTorch Lightning, and their pinned dependencies. Run the synthetic CUDA integration check with that environment (it saves no image):

```powershell
& .\.venv\Scripts\python.exe scripts\check_environment.py inpainting --model-dir .models\big-lama
```

Obtain two clean local stills with consent from everyone visible for private storage and local processing. Use two different backgrounds or body-mask arrangements. Create and manually review a same-size 8-bit grayscale mask for each image, covering both people and their clothing: white (`255`) replaces pixels and black (`0`) keeps them. Save the files under ignored `outputs\task15\inputs\` or pass other local paths. Do not use an empty-scene reference. No suitable consented images are currently present in the workspace.

Run the two cases at 320- and 512-pixel long-side caps, FP32, with two warm-ups and five measured requests for each case and size:

```powershell
& .\.venv\Scripts\python.exe scripts\inpaint_experiment.py `
  --model-dir .models\big-lama `
  --case room_a .\outputs\task15\inputs\room_a.png .\outputs\task15\inputs\room_a-mask.png `
  --case room_b .\outputs\task15\inputs\room_b.png .\outputs\task15\inputs\room_b-mask.png `
  --sizes 320 512 --warmups 2 --repetitions 5
```

The script resizes the image with area interpolation and the binary mask with nearest-neighbor interpolation, preserves aspect ratio, pads right/bottom to a multiple of 8 using symmetric padding, then crops padding from saved results. Its timed boundary covers resize/preparation, transfer, inference, synchronization, and conversion to CPU output; image writes are outside the interval. It reports per-request times, medians/ranges, framework allocation/reservation, and device-wide `nvidia-smi` samples at 250 ms (shorter memory peaks may be missed). It reports visible compute processes without closing applications. A run saves a log, original source/mask copies, resized source/mask, raw prediction, source-preserving composite, and aligned comparison images under a unique ignored `outputs\task15\run-*` directory.

If the 512-pixel run runs out of memory, preserve its log and run one smaller retry at 384 pixels with `--sizes 384`; do not switch to CPU or make repeated resolution retries. See [the Task 1.5 evidence and outcome](docs/TEST_REPORT.md).

### Setup sources

- [Python downloads](https://www.python.org/downloads/windows/)
- [MediaPipe Python setup](https://developers.google.com/edge/mediapipe/solutions/setup_python)
- [PyTorch Windows and CUDA installation](https://docs.pytorch.org/get-started/locally/)
- [Official PyTorch CUDA 13.2 wheel index](https://download.pytorch.org/whl/cu132/)
- [NVIDIA CUDA driver compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/)
- [Pose Landmarker Lite model](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task)
- [LaMa inference instructions](https://github.com/advimman/lama#inference) and [legacy requirements](https://github.com/advimman/lama/blob/main/requirements.txt)

## Documentation

Task 3.4 has a local capture/replay/review tool and validity-aware reconstruction
feathering. Participant calibration is pending; dilation and feather remain
provisional at 2 pixels at 640×480. See [the test report](docs/TEST_REPORT.md).
Reconstruction synthesizes hidden content. Reset the background after moving the
camera or materially changing the scene.

- [Product requirements document](docs/PRD.md)
- [Phase task breakdown and execution checklist](docs/PHASETASK.md)
- [AI assistance disclosure and usage log](docs/AI_DISCLOSURE.md)
