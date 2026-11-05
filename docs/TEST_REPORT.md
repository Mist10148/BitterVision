# Task 1.4 — Pose and Mask Diagnostic Report

**Date (PHT):** November 6, 2026
**Status:** Software path verified; staged interaction trial pending
**Human reviewer / operator:** Pending

## Baseline and evidence boundary

The local diagnostic uses MediaPipe Tasks Pose Landmarker 1.2.2 on CPU, VIDEO mode, `num_poses=3`, segmentation masks enabled, and pose detection/presence/tracking confidence values of 0.5. The Lite asset is Pose Landmarker Lite, float16, version 1, from [Google's bundle](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task). Its SHA-256 is `59929E1D1EE95287735DDD833B19CF4AC46D29BC7AFDDBBF6753C459690D574A`. The [BlazePose GHUM model card](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20BlazePose%20GHUM%203D.pdf) lists Apache License 2.0 and states that multiple people are out of scope. The MediaPipe SDK's separate [license](https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE) is also Apache License 2.0.

Three unscripted camera smoke runs showed varying output: one pose/mask at displayed frame 1099 in the first run, zero poses/masks at frame 433 in the second, then one pose/mask and nine landmarks with visibility below 0.5 at frame 349 in the final fitted-layout run. The runs processed 1,367, 587, and 412 frames. The dark, unstaged camera view had no ground-truth annotation or marked interval, so these outputs do not establish which people, joints, or body pixels Lite can reliably distinguish during a hug or bystander entry, and provide no hug timing. No still or video was saved. No sensor-latency claim is made; application read time follows the return from OpenCV's camera read.

The camera runs also emitted MediaPipe's non-fatal `Using NORM_RECT without IMAGE_DIMENSIONS is only supported for the square ROI` warning. The [official calculator source](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/calculators/util/landmark_projection_calculator.cc) describes that path as supported only for a square ROI. Inference continued and the source-sized mask overlay displayed, but the warning plus the lack of ground-truth landmarks leaves projection accuracy on this non-square camera frame unverified. No custom MediaPipe graph change was made.

## Software verification

| Verification | Status | Evidence |
| --- | --- | --- |
| `& .\.venv\Scripts\python.exe scripts\check_environment.py pose` | PASSED | `PASSED MediaPipe 1.2.2: PoseLandmarker created from pose_landmarker_lite.task`; non-fatal XNNPACK and feedback-manager logs appeared. |
| `& .\.venv\Scripts\python.exe -m unittest discover -s tests -v` | PASSED | 12 tests passed. Seven new diagnostic checks cover non-square asymmetric frame/landmark/mask coordinates including the low-visibility marker, BGR-to-RGB, uniform bounded display fitting, strictly increasing timestamps, missing/mismatched/unaligned masks, two-to-one-to-zero slot clearing, and interval counts/timing that exclude warm-up. All five raw-preview tests passed. |
| `& .\.venv\Scripts\python.exe scripts\pose_diagnostic.py --index 0 --model lite` | PASSED | Opened camera 0, DirectShow, 640×480; printed the expected model hash and CPU/VIDEO/three-pose/mask settings. The three unscripted runs exited after 1,367, 587, and 412 frames; snapshots showed 1/1, 0/0, and 1/1 poses/masks respectively. The final display showed nine low-visibility landmarks and all four fitted panels. No interval was marked and no media was saved. This is not a staged trial and has no ground-truth labels. |
| `& .\.venv\Scripts\python.exe scripts\preview.py --index 0` after the final diagnostic exited | PASSED | Reopened camera 0, DirectShow, 640×480; 536 successful reads in 17.749 seconds, 30.20 observed preview-loop FPS; exited cleanly. This is not a pose benchmark. |
| `git diff --check` | PASSED | No whitespace errors. |

## Live interaction trial

**Setup record:** Camera index 0 opened with DirectShow at 640×480 during the smoke check. Intended device identity, secured mount, framing, lighting, participant distance, camera angle, exposure/focus stability, and operator are unverified. Record these fields before interpreting a staged run. Reuse the same setup if a Full comparison is triggered.

Run `& .\.venv\Scripts\python.exe scripts\pose_diagnostic.py --index 0 --model lite`. Press **1** for apart, **2** approaching, **3** hugging, **4** separating, **5** crossing, or **6** when the bystander is visible with the pair. Scenarios 1–5 expect two people; scenario 6 expects three. Press **0** to end a marked interval; switching to another scenario closes the previous interval. Press **q**, close the window, or press **Ctrl+C** to exit. The first 30 frames are warm-up and excluded from timing distributions. For each interval, retain its console frame/read-time range, sample count, pose/mask count distributions, expected-count frames, inference timing, and complete diagnostic-loop timing.

Annotate representative successes and failures by frame number: which expected person was missing, which joint disappeared or had low visibility, where mask holes or spill occurred, whether result slots changed, and whether the frame is uncertain. Result slots are frame-local; the diagnostic does not associate identities. The machine count summary cannot determine which specific body is missing, so note visual attribution separately.

Still capture is disabled by default. Only use `--save-stills` and **s** after obtaining consent from everyone visible, including the bystander. The app saves annotated PNG stills only under ignored `captures/task14/`; no video is recorded. If no stills are retained, use the frame/time references and operator notes above, and keep the evidence limitation explicit.

| Scenario | Expected people | Frame range | Observed poses / masks | Joint and mask findings | Inference / diagnostic-loop timing | Evidence reference | Status |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| Standing apart | 2 | Pending | Pending | Pending | Pending | No staged trial evidence | COULD-NOT-RUN |
| Approaching | 2 | Pending | Pending | Pending | Pending | No staged trial evidence | COULD-NOT-RUN |
| Hugging | 2 | Pending | Pending | Pending | Pending | No marked hug interval or annotated frames | COULD-NOT-RUN |
| Separating | 2 | Pending | Pending | Pending | Pending | No staged trial evidence | COULD-NOT-RUN |
| Brief crossing | 2 | Pending | Pending | Pending | Pending | No staged trial evidence | COULD-NOT-RUN |
| Bystander enters while pair remains visible | 3 | Pending | Pending | Pending | Pending | No staged trial evidence | COULD-NOT-RUN |

## Conditional model comparison

**Decision:** PENDING. The staged Lite trial has not occurred, so the agreed material-failure trigger cannot be assessed. Compare official Pose Landmarker Full float16 v1 only if an expected person is visibly missed in at least three frames covering at least 10% of a marked hug interval, or the same mask spills onto the visible bystander in at least three annotated frames. Compare the triggering failure and timing on the same documented scene. Record the Full asset's exact download URL, SHA-256, applicable model-card terms, and package/device settings before using it. Do not record `NOT NEEDED` until an adequate Lite trial establishes that the trigger was absent.

## Next action

An operator should identify and secure the intended camera, frame two willing participants fully, record the setup, and run the six marked scenarios with the diagnostic command above. Add the interval summaries and consented private still references—or frame-based notes if no media is retained—before deciding whether to compare Full.
