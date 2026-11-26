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

## Task 1.5 — Big-LaMa still-image experiment

**Date (PHT):** November 8, 2026
**Status:** Synthetic CUDA integration passed; real two-person experiment pending inputs
**Human reviewer / operator:** Pending

### Artifact and terms

The selected artifact is the upstream-instructions-linked `smartywu/big-lama` archive at Hugging Face revision `05cb2be7f8dbe6ca7c6e78f4fc827a4b2baaa4a`. The source checkout is `advimman/lama` at `786f5936b27fb3dacd2b1ad799e4de968ea697e7`; the adapter imports its generator builder rather than `bin/predict.py`, which selects CPU and imports the broader prediction/data stack. The original LaMa predictor import failure at `albumentations` remains historical Task 1.2 evidence.

| Artifact | Source / revision | SHA-256 | Terms status |
| --- | --- | --- | --- |
| `big-lama.zip` | `smartywu/big-lama`, `05cb2be7f8dbe6ca7c6e78f4fc827a4b2baaa4a` | `F1B358CA24093B93A106183B98A3DEA6E8ED09F3B43EA7251EB2C81E7B4575F6` | Community-hosted checkpoint; host README declares Apache-2.0 and credits original authors. That is the uploader's claim, not independently confirmed as the upstream checkpoint license. Archive contains no separate license file; exact checkpoint terms and provenance still require human review. |
| `models/best.ckpt` | Extracted from the pinned archive above | `FCCB7ADFFD53EC0974EE5503C3731C2C2F1E7E07856FD9228CDCC0B46FD5D423` | Same checkpoint terms uncertainty. |
| LaMa source | `advimman/lama`, commit `786f5936b27fb3dacd2b1ad799e4de968ea697e7` | Source checkout | Source code has its own Apache-2.0 license. This code license does not establish the checkpoint's terms. |

The upstream inference instructions link the community-hosted archive, whose README says it is hosted for easier download. No checkpoint conversion or export was used. The zip structure and archive integrity were checked before extracting the checkpoint. Both model and source remain under ignored `.models/`; no new package or OpenCV provider was installed. The LaMa source-code license is not treated as a license grant for the separate checkpoint weights.

### Machine and input boundary

The canonical checkout is `D:\Vscode Projects\BitterVision`, on `main` at `3cb3dcd` before these Task 1.5 edits. Runtime: Windows, Python 3.12.10, PyTorch 2.12.1+cu132, CUDA runtime 13.2, torchvision 0.27.1+cu132, NumPy 2.5.4, OpenCV 5.0.0, Pillow 13.0.0, Hydra 1.3.8, OmegaConf 2.3.1, PyTorch Lightning 2.6.6, scikit-image 0.26.0, MediaPipe 1.2.2. Device: NVIDIA GeForce RTX 4050 Laptop GPU, driver 610.62, 6,141 MiB reported total memory.

No files were present under `captures/`, `recordings/`, or `outputs/`; no participant consent, source still, or manually reviewed mask was available. No participant media was created, processed, or sent to an external tool. Consequently there is no input provenance, mask author/correction record, real output directory, or visual quality result for this report. The synthetic check below saved no media.

Immediately before the final synthetic check, the `nvidia-smi` sample reported 1,117 MiB used and 4,804 MiB free. A Windows process snapshot listed Codex, Edge, Discord, Viber, NVIDIA Overlay/Broadcast, NitroSense, and Windows shell/system processes. The WDDM compute-process query returned PID 2032 as insufficient permissions and no per-process memory values for the listed processes. These are preflight observations only, not samples taken during an experiment; no applications were closed. The runner samples device memory every 250 ms and may miss short peaks, and it records process details only when the driver exposes them.

### Integration and preprocessing contract

`scripts/inpaint_experiment.py` verifies the source commit, loads the generator configuration, and safely loads only the generator weights from `best.ckpt` on CPU with `weights_only=True`. The required Lightning/OmegaConf metadata types are narrowly allowlisted; unused `defaultdict` metadata is converted to a plain dictionary. The model and input tensors are explicitly placed on `cuda:0`, run in evaluation/inference mode, and never fall back to CPU. Model state/input placement was checked by the passing smoke run.

The input contract is a clean RGB 8-bit still and a same-size 8-bit grayscale binary mask with values only `0` or `255`; white pixels (`255`) are replaced and black (`0`) retained. Image and mask preserve aspect ratio at each long-side cap. The image uses area interpolation and the mask nearest-neighbor; arrays become float32 NCHW tensors in `[0,1]`. Padding is symmetric on the right/bottom to a multiple of 8, then removed from outputs. The raw generator prediction is saved separately from a composite that preserves unmasked source pixels. Both outputs are cropped to the resized source dimensions; they are not enlarged back to original dimensions. Unreadable files, mismatched dimensions, non-binary values, invalid array shapes/types, and empty masks are rejected before inference.

Deterministic tests cover white/black mask polarity, asymmetric non-square resize/padding alignment, invalid arrays, and unreadable/mismatched files. No test claims participant reconstruction quality.

### Commands and observed results

Commands were run from `D:\Vscode Projects\BitterVision` with the existing `.venv`:

| Command | Status | Actual result |
| --- | --- | --- |
| `& .\.venv\Scripts\python.exe -m unittest discover -s tests -v` | PASSED | 16 tests passed: four inpainting contract checks, seven pose diagnostic checks, and five preview checks. |
| `& .\.venv\Scripts\python.exe scripts\check_environment.py opencv` | PASSED | `PASSED OpenCV 5.0.0: synthetic grayscale image (3, 4)` |
| `& .\.venv\Scripts\python.exe scripts\check_environment.py pose` | PASSED | `PASSED MediaPipe 1.2.2: PoseLandmarker created from pose_landmarker_lite.task`; non-fatal XNNPACK/feedback-manager messages appeared. |
| `& .\.venv\Scripts\python.exe scripts\check_environment.py gpu` | PASSED | `PyTorch 2.12.1+cu132; CUDA runtime=13.2; available=True`; `PASSED CUDA device=NVIDIA GeForce RTX 4050 Laptop GPU tensor=cuda:0 result=36`. |
| `& .\.venv\Scripts\python.exe -m pip check` | PASSED | `No broken requirements found.` |
| `& .\.venv\Scripts\python.exe scripts\check_environment.py inpainting --model-dir .models\big-lama` | PASSED | `PASSED Big-LaMa synthetic CUDA check: output=80x64 device=cuda:0 precision=float32 elapsed_ms=270.868`. The single synthetic request is an integration smoke check, not the planned measured benchmark. A non-fatal message noted Triton was unavailable for FLOP counting. |
| `& .\.venv\Scripts\python.exe -m py_compile scripts\inpaint_experiment.py scripts\check_environment.py tests\test_inpaint_experiment.py` | PASSED | All three files compiled. |
| `& .\.venv\Scripts\python.exe scripts\inpaint_experiment.py --help` | PASSED | Documented CLI options rendered, including two repeated `--case` groups, sizes, warm-ups/repetitions, and `--smoke-check`. |
| `git diff --check` | PASSED | Final check after the implementation and documentation edits reported no whitespace errors. |
| Real two-case CLI | COULD-NOT-RUN | No consented source/mask pairs were supplied. The 320/512 (or one allowed 384 recovery), repeated timings, per-size memory, saved comparisons, and participant visual inspection were not run. |

### Result, limitations, and next action

The checkpoint can be safely loaded into the pinned LaMa generator and perform one synthetic FP32 request on the RTX 4050 using the current environment. The smoke request returned an 80×64 composite in 270.868 ms; its timing is not comparable to the planned 320/512 request-to-result measurements and includes neither model load reporting nor repeated warm-up/measurement statistics. No participant-scale GPU allocation/reservation peaks or experiment-time device memory samples are available. The preflight had about 4.7 GiB free, but this does not guarantee that a participant case at either size will fit.

No source/mask/result comparisons exist to assess face/body remnants, mask errors, structure breaks, blur, seams, or implausible content. Hidden-scene accuracy remains unknown without ground truth. The real feasibility outcome and human review remain pending; the synthetic result does not establish successful person removal. Checkpoint terms/provenance review also remains open because the Apache-2.0 statement is the community host's claim, with no separate weights license in the archive. After receiving two consented stills and manually reviewed masks, run the README CLI and inspect all four case/size comparisons. If the 512 run fails with CUDA OOM, preserve the failure and make only the documented 384-pixel retry.

## Task 2.1 — Frame-aligned perception and conservative tracking

**Date (PHT):** November 9, 2026

**Status:** User-approved coding scope complete; live participant validation pending

**Human reviewer / operator:** Pending

### Implemented behavior

`scripts/perception.py` adapts 33-landmark MediaPipe observations and optional probability masks into typed, frame-aligned records with validation reasons. Source-pixel torso geometry uses visible shoulders/hips. The local tracker applies gated position/scale/motion matching with mutual-best and alternative-margin checks. Ambiguous matches receive no ID, invalid torso evidence is unavailable, and temporarily lost tracks expose summaries only. Read timestamps remain separate from adjusted inference timestamps. Scene/dimension changes clear tracks; rejected ordering leaves state unchanged; reset does not reuse IDs. See `docs/TECHNICAL.md` for provisional defaults and API details.

The existing diagnostic accepts `--tracking`, annotates current-frame IDs/statuses and ambiguity/loss counts, and uses validated owned masks. Existing interval keys, warm-up/timing summaries, consent-gated still capture, and exit behavior are retained. A mocked two-frame run verifies both enabled and disabled paths and camera/model cleanup. Those mocks do not establish real camera or MediaPipe model performance.

### Verification environment and results

The current checkout is `E:\BitterVision`, using local Python 3.12.10. The first suite attempt could not import the existing test modules because the local environment lacked OpenCV and other dependencies. Installed the already-declared NumPy 2.5.4, opencv-contrib-python 5.0.0.93, and Pillow 13.0.0 pins. Installed PyTorch 2.12.1+cpu from the official CPU wheel index and its dependencies to run the existing tensor/preprocessing tests. This is a CPU-only test environment, not reproduction of the documented CUDA demo environment. The tracked requirements files were not changed; no new project dependency was introduced. MediaPipe model initialization, CUDA checks, and the live diagnostic were not run in this task.

| Check | Result | Evidence boundary |
| --- | --- | --- |
| `& .\.venv\Scripts\python.exe -m unittest discover -s tests -v` | PASSED — 38 tests | 22 new adapter/tracking/diagnostic tests plus 16 existing tests; synthetic arrays, temporary synthetic input files, and mocked capture/model only. |
| Adapter/association scenarios | PASSED | Non-square coordinates, optional presence, low confidence, malformed/non-finite poses, invalid/owned masks, count mismatch, reordered detections, scale/jump gates, one-to-one matching, ambiguous crossing/bystander competition, brief loss, timeout/re-entry, irregular timestamps, rejected ordering, reset, and scene/dimension changes. |
| Diagnostic integration | PASSED | Labels/counts, source-aligned valid masks, cleared invalid masks, mismatched frame rejection, opt-in/default mocked runner, actual read-clock propagation, and resource cleanup. |
| `& .\.venv\Scripts\python.exe scripts\pose_diagnostic.py --help` | PASSED | Includes `--tracking` and existing options. |
| `& .\.venv\Scripts\python.exe -m scripts.pose_diagnostic --help` | PASSED | Package invocation remains supported. |
| `& .\.venv\Scripts\python.exe -m py_compile scripts\perception.py scripts\pose_diagnostic.py tests\test_perception.py` | PASSED | New and modified Python files compile. |
| `uv pip check --python .venv/Scripts/python.exe` | PASSED | All 13 installed packages are compatible; this is not a check that the complete README environment is installed. |
| `git diff --check` | PASSED | No tracked-diff whitespace errors. |
| Live crossing, occlusion, leaving/re-entry, and bystander trials | NOT RUN | Requires staged consenting participants and a working camera/model environment. No footage was captured or saved. |

### Remaining validation

Coding acceptance is complete. Real-scene identity continuity, overlap behavior, coordinate projection, and threshold calibration remain unverified. Conservative matching can interrupt tracks; sustained ambiguity followed by timeout creates new IDs rather than recovering identity. Before treating the full Task 2.1 behavioral gate as validated, run the README command in the demo environment and mark the existing scenarios, recording identity switches, uncertain intervals, mask ownership, and recovery behavior. Existing Phase 1 participant-feasibility gaps remain open. Human review is pending; no hug detector, covering, reconstruction worker, or cache was added.

## Task 2.2 — Hug evidence calculation

**Date (PHT):** November 9, 2026

**Status:** User-approved coding scope complete; recorded-interaction comparison and calibration pending

**Human reviewer / operator:** Pending

### Implemented behavior

`scripts/hug_evidence.py` consumes the existing `TrackingResult`, preserves its frame metadata, and evaluates every eligible canonical track-ID pair independently. Each pair exposes proximity, arm, and movement statuses/values/reasons plus contributing wrist/forearm labels. Low-confidence, missing, invalid, lost, or ambiguous observations cannot supply positive evidence. New identities seed history but do not immediately qualify. A valid failed cue makes combined evidence fail; otherwise missing cues remain unavailable. Only matched identities with all cues passing produce a current-evidence pass.

Movement compares normalized separation against the latest fresh sample at/before the 0.5-second look-back target. Reference tolerance is 0.2 seconds; gaps over 0.2 seconds restart pair history. Missing/ambiguous/unavailable/new identities, resets, and scene/source-coordinate changes invalidate history as specified in `docs/TECHNICAL.md`. History is bounded to 0.7 seconds by default. This is a projected-motion heuristic, not a semantic hug classifier or room-space distance estimator.

The opt-in `--hug-evidence` flag automatically enables tracking and adds a bounded panel below the source-aligned diagnostic, showing every pair supported by the three-person model capacity, cue values, and explanations. Ordinary and tracking-only modes keep the existing behavior. No confirmation timer, selected-pair lock, cover, reconstruction, recording, or automatic still capture was added.

### Verification environment and results

Used the existing local Python 3.12.10 test environment documented under Task 2.1; no package or project dependency was added. The existing inpainting preprocessing tests ran on the local CPU-only PyTorch build. No CUDA computation, real MediaPipe model inference, webcam access, participant footage, or clip comparison occurred in this task.

| Check | Result | Evidence boundary |
| --- | --- | --- |
| `& .\.venv\Scripts\python.exe -m unittest discover -s tests -v` | PASSED — 66 tests | 28 new hug-evidence/diagnostic tests plus 38 existing tests. Synthetic geometry, arrays, and mocked capture/model only. |
| Geometry and cue combinations | PASSED | Non-square pixel mapping, unequal torso scale, inclusive thresholds, both people/both arms, wrist/forearm evidence, clamped/zero-length segments, missing/low-confidence joints, torso confidence, no-arm negatives, fail/unavailable precedence, and configuration validation. |
| Pair history | PASSED | Stable/approaching/separating motion, warm-up, irregular timestamps, reference freshness, long gaps, absence/ambiguity, invalid geometry, new IDs, lost summaries, reordered results, three independent pairs, scene/dimension/reset handling, bounded history, duplicate-ID rejection, ordering rejection without mutation, and preserved input records. |
| Diagnostic integration | PASSED | All three pair labels, values/reasons, no-pair explanation, bounded panel, unchanged dashboard pixels, stale evidence-frame rejection, flag propagation, automatically enabled tracking, retained intervals, consent-gated still saving, and camera/model cleanup. Existing plain/tracking-mode tests also passed. |
| `& .\.venv\Scripts\python.exe scripts\pose_diagnostic.py --help` | PASSED | Includes `--hug-evidence` and existing options. |
| `& .\.venv\Scripts\python.exe -m scripts.pose_diagnostic --help` | PASSED | Package invocation supported. |
| `& .\.venv\Scripts\python.exe -m py_compile scripts\hug_evidence.py scripts\pose_diagnostic.py tests\test_hug_evidence.py` | PASSED | New/modified Python files compile. |
| `git diff --check` and new-file whitespace scan | PASSED | No trailing whitespace or merge markers in the new implementation/tests. |
| Recorded hugs and negative interactions | NOT RUN | No consented recordings supplied; no measured false-positive/false-negative claims or threshold tuning. |

### Remaining validation

Run the README hug-evidence diagnostic in the configured demo environment and compare cues against the reserved positive/negative recordings before tuning. Document actual false positives, unavailable intervals, pose/mask failures, and unsupported depth/overlap cases. A stable close interaction with an arm near another torso may still pass these heuristics; real hug accuracy has not been established. All thresholds remain provisional. Human review, Phase 1 feasibility trials, and Task 2.1 live-validation gaps remain open. Task 2.3 will add sustained timing/confirmation separately.

## Task 2.3 — Hug timing, confirmation, and release

**Date (PHT):** November 9, 2026

**Status:** User-approved coding scope complete; live calibration and human review pending

**Human reviewer / operator:** Pending

### Implemented behavior

`scripts/interaction.py` adds typed configuration, state, confirmation-event, and interaction-result records. The state machine consumes matching tracking/evidence frames, uses actual read timestamps, waits for one passing pair when idle, and accumulates only observed same-pair qualifying time. Candidates pause without adding unavailable time, restart after long gaps or identity loss, and never combine evidence from different pairs. Confirmation locks the pair and emits one event; recovery from release does not emit another. Release uses one adverse-evidence clock, including any trusted-state hold. Current identity uncertainty is exposed independently of the retained lock.

Interaction generations increase on candidate starts and invalidation. Reset, mode-off, scene changes, and termination prevent old interaction work from remaining current. Invalid ordering/metadata, duplicate IDs/pairs, and malformed passing evidence are rejected before mutation. See `docs/TECHNICAL.md` for the exact state and timing contract, including gap handling and inclusive boundaries.

`--interaction` enables tracking/evidence automatically, starts interaction mode enabled, and adds a bounded state/progress panel. Keys d/r toggle/reset on the next processed frame and clear evidence history. Confirmation logging includes pair, frame/read-time reference, and generation. Existing modes, scenario intervals, timing, cleanup, and consent-gated still capture remain supported. No cover, reconstruction request, cache, recording, or automatic still save was added.

### Verification environment and results

Used the existing Python 3.12.10 test environment. No packages were installed and no dependency files changed. The existing inpainting preprocessing tests use the local CPU-only PyTorch build documented under Task 2.1. No webcam, real MediaPipe inference, participant media, CUDA check, or live calibration was performed.

| Check | Result | Evidence boundary |
| --- | --- | --- |
| `& .\.venv\Scripts\python.exe -m unittest discover -s tests -v` | PASSED — 96 tests | 30 new state-machine/pipeline/diagnostic tests plus 66 existing tests; synthetic observations and mocked capture/model only. |
| State and timing scenarios | PASSED | All five states, single/multiple-pair selection, candidate retention, locked-pair behavior, timestamp boundaries, irregular intervals, long gaps, unavailable pauses, failed cues, identity uncertainty, pair changes, one-shot events, release/recovery/expiry, mode/reset/scene changes, monotonic generations, and rejection without mutation. |
| Actual tracker/evidence/machine pipeline | PASSED | Synthetic stationary pair warms up movement history and confirms at 2.0 seconds: 0.5-second evidence warm-up plus 1.5 observed qualifying seconds. Exactly one event is emitted through the remainder of the sequence. This is not an end-to-end latency measurement or real hug test. |
| Mocked diagnostic integration | PASSED | Flag propagation, automatic perception/evidence enablement, bounded panel labels, stale-frame rejection, next-frame d/r behavior, evidence history reset, once-only confirmation logging, scenario reporting, consent-gated explicit still saving, and model/camera cleanup. Existing plain/tracking/evidence tests also pass. |
| `& .\.venv\Scripts\python.exe scripts\pose_diagnostic.py --help` | PASSED | Includes `--interaction` and existing options. |
| `& .\.venv\Scripts\python.exe -m scripts.pose_diagnostic --help` | PASSED | Package invocation supported. |
| `& .\.venv\Scripts\python.exe -m py_compile scripts\interaction.py scripts\pose_diagnostic.py tests\test_interaction.py` | PASSED | New and modified Python files compile. |
| `git diff --check` and new-file whitespace scan | PASSED | No whitespace errors or merge markers in new implementation/tests. |
| Live participant timing/calibration and human review | NOT RUN | Confirmation 1.5 seconds, maximum gap 0.2 seconds, unavailable tolerance 0.2 seconds, and release 0.5 seconds remain provisional and uncalibrated. |

### Remaining validation

Run the interaction diagnostic in the demo environment with the reserved consented hug/negative recordings or staged participants. Measure actual confirmation delays, identity losses, unavailable periods, and release behavior before changing thresholds. The state machine cannot repair false-positive evidence or unvalidated multi-person perception. Phase 1 feasibility, Task 2.1 live tracking trials, Task 2.2 false-positive analysis, and human review remain open. Task 2.4 below adds covering; asynchronous reconstruction remains Task 2.6.

## Task 2.4 — Selected-participant masks and immediate cover

**Date (PHT):** November 9, 2026

**Status:** Task 2.4 coding complete; live validation and human review pending

**Human reviewer / operator:** Pending

### Implemented behavior and verification

`apply_cover` consumes the original BGR frame with matching perception/interaction metadata. It independently cleans current selected-ID masks, uses opaque interiors with outward feathering, and preserves every zero-alpha source pixel exactly. It keeps no mask history. Trusted confirmed/releasing pairs may render; missing selected silhouettes produce partial/unavailable coverage, and uncertain identities suppress the effect. Non-selected masks, including unassigned observations, supply conservative guards. Unknown non-selected silhouettes suppress coverage rather than risking bystander corruption. Incorrect model attribution remains a limitation.

`--cover` enables tracking/evidence/interaction and presents equal-scale, same-frame original/covered images above existing diagnostic panels. The alert and coverage status are drawn outside source-image pixels. Existing d/r, scenarios, exits, and consent-gated explicit still saving remain supported. Inpainting is not called.

Used the existing project `.venv`; no packages were installed or dependency files changed. All media inputs were synthetic arrays and mocked capture/model results. No webcam, real model inference, participant media, GPU benchmark, or physical edge calibration was used.

| Check | Result | Evidence boundary |
| --- | --- | --- |
| `& .\.venv\Scripts\python.exe -m unittest discover -s tests -q` | PASSED — 113 tests | 17 new cover/integration tests plus all 96 existing tests. |
| Attribution and conservative protection | PASSED | Reordered selected IDs, third-person exclusion, overlapping assigned/unassigned non-target protection and guard, unavailable non-target suppression, and fully blocked effect. |
| Morphology/composition | PASSED | Inclusive threshold, noise cutoff, enclosed small holes, retained large holes, border foreground/background, empty/full arrays, scale arithmetic, opaque target interiors, outward fractional alpha, exact zero-alpha pixels, and unchanged source/mask arrays. |
| Failure/state handling | PASSED | Missing/invalid/empty selected masks, absent/new/ambiguous identities, stale metadata, duplicate IDs, malformed pairs, wrong frame dtype, stateless movement without trails, trusted release, real-machine reset/mode-off/release expiry. |
| Mocked real pipeline | PASSED | Real tracker/evidence/interaction/cover processing over synthetic results: first cover shares the confirmation event's frame metadata; preceding frames are inactive; reset/mode-off clear the effect. Camera/model mocks close once; saving stays disabled. |
| Comparison panel | PASSED | Source images and underlying dashboard preserved exactly; alert drawn in a separate strip. |
| Direct and package CLI `--help` | PASSED | Both advertise `--cover` with automatic pipeline enablement and d/r controls. |
| `python -m py_compile scripts/cover.py scripts/pose_diagnostic.py tests/test_cover.py` | PASSED | New/modified Python files compile. |
| Diff and new-file whitespace checks | PASSED | No whitespace errors or merge markers. |
| Live edge/clothing/bystander trials and human review | NOT RUN | Morphology and perception remain uncalibrated. Synthetic same-update activation does not establish measured live confirmation-to-display latency. |

### Operator handoff — live validation still required

1. With consenting participants, run the README `--cover` command using the confirmed camera index and fixed full-body framing. Keep saving disabled unless everyone visible consents to explicit still capture.
2. Record actual resolution, lighting, framing, model, and defaults. Inspect body edges and arm gaps with both dark and light clothing. Tune small-component/hole areas and dilation/feather radii at that resolution, recording before/after values and visible tradeoffs.
3. Stage approach, sustained hug, small movement, separation, and re-entry. Verify prompt cover after confirmation, opaque interiors, no historical trails, and clean release/reset/mode-off behavior. Record frame/read-time references and visible failures without claiming sensor-level latency.
4. Add a visible third person, first separable and then overlapping/crossing the pair. Inspect guard clipping, bystander pixel preservation, and truthful partial/unavailable statuses. Record model attribution failures; do not describe inseparable people as reliably preserved.
5. Record missing-silhouette and uncertain-identity behavior when observable. Confirm no rectangle or stale mask is substituted. Attach an attributed human review and actual measurements before marking the remaining Task 2.4 checklist items complete.

## Task 2.5 — Initial operator interface

**Date (PHT):** November 9, 2026

**Status:** Task 2.5 coding complete; live operator validation, calibration, and human review pending

**Human reviewer / operator:** Pending

### Implemented behavior and evidence boundary

`--operator` enables the full detection/cover pipeline, starting enabled at Standard sensitivity with debug hidden. Equal-scale original/filtered views use matching source-frame metadata. Status/help/labels are separate from image pixels. d/r, [ / ], a synchronized trackbar, g, q/Esc, scenario keys, and consent-gated explicit still saving provide the planned controls. Closing debug does not close main. Operator presentation takes precedence over combined diagnostic flags; prior modes retain their behavior.

Low/Standard/High presets change only normalized torso/arm distance cutoffs (1.25/0.40, 1.50/0.50, 1.75/0.60). Actual changes reset evidence and interaction on the next frame, retaining track IDs and monotonic interaction generations. All presets remain provisional; geometry boundary tests do not establish real hug accuracy or a calibrated operating range.

Timing reports distinct processed submissions over two seconds, latest completed application-read-to-submission age, and confirmation-to-first-positive-alpha submission delay, with at most 120 age/delay samples for p95 console summaries. Measurements include OpenCV event pumping and exclude unknown sensor buffering and physical screen presentation. They are not raw camera FPS, sensor latency, or the intentional hug confirmation duration. Invalidated generations discard pending delay samples.

Used the existing local `.venv` with synthetic images, synthetic poses/masks, deterministic clocks, and mocked camera/model/HighGUI calls. No dependency was added or installed. No webcam, real model inference, participant media, or GPU/hardware benchmark was used.

| Check | Result | Evidence boundary |
| --- | --- | --- |
| `& .\.venv\Scripts\python.exe -m unittest discover -s tests -q` | PASSED — 129 tests | 16 new operator tests plus all 113 existing tests. |
| Presets and controls | PASSED | Exact preset values, unchanged safeguards, real evidence at inclusive boundaries, geometry rejection outside cutoffs, low-confidence/new-identity safeguards, queued/clamped changes, unchanged-value no-op, slider/keyboard synchronization, candidate and confirmed resets, preserved IDs/generations. |
| Deterministic timing | PASSED | Startup N/A, distinct-frame counting, rolling-window expiry, age arithmetic, same-frame and delayed usable cover, once-only samples, generation invalidation, explicit pending clear, bounded histories, p95 summary, invalid clocks. |
| Operator rendering | PASSED | Equal-scale source-aligned images with exact expected resized pixels; labels, help, warnings, all required status variants, stale-metadata rejection, bounded canvas, and text extents for small/default/large inputs. |
| Mocked integration | PASSED | Real tracker/evidence/machine/cover pipeline with moving synthetic masks; changes during candidates and immediately after confirmation; next-frame reset/mode changes; debug toggle/native-close simulation; explicit saving only with consent flag; scenario reporting; q/Esc/main close/read failure/interruption cleanup and independent restart. |
| Direct/package CLI help | PASSED | Both advertise `--operator`; flag propagation keeps saving disabled by default. |
| `python -m py_compile scripts/operator_ui.py scripts/pose_diagnostic.py tests/test_operator_ui.py` | PASSED | New/modified Python files compile. |
| Diff/new-file whitespace and merge-marker checks | PASSED | No whitespace errors or merge markers. |
| Synthetic visual inspection | PASSED | Inspected `outputs/task25-synthetic/operator-debug-off.png`, `operator-debug-on.png`, and `debug-window.png` locally. Main labels/status/help are readable, images align, and diagnostics remain separate. Outputs are ignored synthetic illustrations; native trackbar appearance is not validated by these array renders. |
| Live operator usability, calibration, camera latency, physical exit/restart | NOT RUN | No teammate trial or hardware measurements claimed. |

### Operator handoff — live validation still required

1. Have another teammate launch the README `--operator` command with the confirmed camera index and consenting participants. Record operator/date, device, resolution, lighting/framing, and whether labels, status, help, and native trackbar are readable and usable.
2. Exercise slider and [ / ] changes during ordinary movement, a candidate, and immediately after confirmation. Confirm synchronized values, next-frame clearing, preserved settings/IDs, fresh confirmation, endpoint behavior, and visible provisional threshold explanations. Record actual false positives/misses for later Task 2.7 calibration.
3. Toggle d/r and debug while people move; close/reopen debug without stopping main. Verify scenario controls and off-by-default saving. Check dark/light clothing, edges, movement, separation, and a visible/crossing bystander using the Task 2.4 handoff.
4. Record processed update rate, application age, and confirmation-to-cover sample counts/latest/p95 from the console. Distinguish these application clocks from sensor-to-screen latency and the confirmation persistence threshold. Record performance with debug off and on rather than assuming the synthetic tests establish hardware targets.
5. Quit via q, Esc, main close, and Ctrl+C, then relaunch to verify physical camera release. Add attributed usability review and measurements before checking the remaining Task 2.5 live-validation items or claiming teammate operability.

## Task 2.6 — Early asynchronous reconstruction worker

**Date (PHT):** November 9, 2026

**Status:** Task 2.6 coding complete; local CUDA integration blocked, with GPU success, live validation, and human review pending

**Human reviewer / operator:** Pending

### Implemented behavior

`--reconstruct` enables operator mode plus one spawned reconstruction process and a bridge thread for IPC. Main-thread work is snapshot copying and bounded-slot submission/polling. The child lazily loads the existing LaMa CUDA adapter, processes one job at a time, and reuses its model after successful requests. There is one active job, one replaceable newest pending request, and one completion slot. Default processing is a 320-pixel long side, float32, existing aspect/padding/color/mask conventions, and no CPU fallback.

Requests/results retain source frame/read-time/scene/interaction identifiers and selected pair/coverage attribution. One snapshot is attempted per confirmed interaction when a trusted target mask is usable. Missing silhouettes defer it; partial coverage is labeled. Reset, mode-off, sensitivity/scene/dimension/identity changes, and interaction termination invalidate pending work/previews; stale successes/errors cannot update current UI. Timeout/failure blocks retries of the affected key until explicit reset. Live covering remains current; successful results are shown only as labeled source/result snapshots. No cache or historical-pixel live overlay is implemented.

### Verification environment and results

Used the existing local `.venv`; `torch==2.12.1+cpu` reports `torch.cuda.is_available() == False`. Model/checkpoint/source assets are present. No packages were installed or dependency files changed. Tests use CPU tensors, synthetic arrays, spawned synthetic engines, event-controlled blocked inference, deterministic/mocked UI work, and injected failures. No webcam, real participant media, successful LaMa inference, or GPU benchmark occurred in this task.

| Check | Result | Evidence boundary |
| --- | --- | --- |
| `& .\.venv\Scripts\python.exe -m unittest discover -s tests -q` | PASSED — 145 tests | 16 new reconstruction tests plus all 129 existing tests; observed suite duration 25.451 seconds. |
| Request/result and adapter boundaries | PASSED | Owned immutable snapshots, identifiers, nonempty binary masks, BGR/RGB and 0/255 conversion, retained processing metadata, model reuse, shape/type/duration rejection, wrong/non-finite predictions before uint8 conversion. Existing resize/padding tests also pass. |
| Spawned worker scheduling | PASSED | Actual synthetic child success; one completion slot replaces an unread result; event-blocked active job with newest pending replacement; main-thread polling/status remains available while the child waits. |
| Invalidation and controls | PASSED | Stale successes/errors rejected after reset, mode-off, sensitivity-generation changes, scene/dimension changes, replacement pair/interaction, and uncertainty. Identity recovery does not duplicate an attempted interaction. Deferred/partial submission, one attempt, explicit retry, metadata rejection. |
| Errors, timeout, exit, cleanup | PASSED | Model-construction exception, invalid output, forced child exit, active timeout including startup, error latch/reset, blocked child termination, repeated close, and two-second cleanup bound. |
| Mocked diagnostic integration | PASSED | Real perception/evidence/interaction/cover pipeline continues 27 UI updates with a mocked blocked/result worker, one snapshot submission, one preview opening/dismissal, reset invalidation, and worker/camera/model cleanup. Existing control/exit tests remain passing. |
| Direct/package pose and reconstruction CLI help | PASSED | `--reconstruct`, camera-free `--smoke`, and smoke `--timeout` advertised; reconstruction flag keeps saving off by default. |
| Compilation / whitespace / merge-marker checks | PASSED | New/modified Python files compile; no whitespace errors or merge markers. |
| Synthetic visual inspection | PASSED | Inspected ignored `outputs/task26-synthetic/snapshot-preview.png`, `running.png`, `unavailable.png`, and `snapshot-ready.png`; live cover/status remains separate from labeled, aligned snapshot images. These are synthetic illustrations, not LaMa outputs. |
| Real camera-free worker smoke | BLOCKED — exit 1 | Spawned real adapter returned the CUDA-unavailable error below; no CPU fallback or model inference. |
| Demo-laptop GPU success, participant quality/responsiveness, human review | NOT RUN | Local CPU-only environment cannot establish these outcomes. |

### Exact integration failure and recovery

Command:

```powershell
& .\.venv\Scripts\python.exe -m scripts.reconstruction --smoke
```

Observed output:

```text
request=1 frame=1 scene=0 interaction=1 pair=1/2 status=unavailable total_ms=1985.0 inference_ms=None size=0x0
ExperimentError: CUDA is unavailable; this experiment requires cuda:0 and will not fall back to CPU. Check CUDA/model setup; press r to retry after fixing it.
```

This is a recorded environment blocker, not an inpainting latency benchmark. The prior Task 1.5 success was on the separate CUDA-enabled demo laptop; it does not establish this worker's GPU success. Do not install unrelated legacy LaMa requirements or claim a CPU fallback as the CUDA check.

### Demo-laptop operator handoff

1. Use the README's project-local CUDA environment on the demo laptop. Confirm `scripts/check_environment.py gpu` reports CUDA computation, verify the recorded model hashes and pinned source revision, and rerun the worker smoke. Record command, versions/device, status/dimensions, total/inference timing, and exact error or success. Do not overwrite this checkout's environment merely to conceal the local failure.
2. With consenting participants and fixed camera framing, launch `scripts/pose_diagnostic.py --index 0 --model lite --reconstruct`. Confirm the live cover remains usable during model loading/inference and a separately labeled source/result snapshot arrives. Evaluate actual target-mask/edge/reconstruction quality rather than interpreting synthetic arrays as participant evidence.
3. During slow inference, exercise mode-off, reset, sensitivity changes, separation, and a new interaction. Confirm stale snapshots/errors never appear; only the newest useful waiting interaction is processed. Observe bystander/uncertain-mask behavior and record frame/generation references.
4. Close the snapshot preview and confirm capture continues without reissuing that interaction. On reconstruction error, fix the cause and press r, then reconfirm. Record timeout/failure recovery without unlimited retries.
5. Quit while inference is active via q/Esc/main close/Ctrl+C and relaunch. Verify camera/GPU process release and record any cleanup warning. Add attributed human review and live processed-update/latency measurements before claiming successful GPU integration or live responsiveness. Full cache/validity/live composition remains Phase 3.


## Task 3.1 — source-aligned reconstruction contract

**Date (PHT):** November 15, 2026. **Human review:** pending. The prior Task 2.6 CPU-only failure is historical; this checkout now has CUDA available. No participant images or recordings were used.

- **PASSED** `& .\.venv\Scripts\python.exe -m unittest discover -s tests -v`: 148 tests, OK, including source ownership, asymmetric geometry, thin-mask loss, non-finite prediction, painted-cover distinction, stale results, warm-up failure/restart and bounded shutdown.
- **PASSED** `& .\.venv\Scripts\python.exe -m pip check`: No broken requirements found.
- **PASSED** `& .\.venv\Scripts\python.exe scripts\check_environment.py gpu`: CUDA available; NVIDIA GeForce RTX 4050 Laptop GPU; tensor result 36.
- **PASSED** `& .\.venv\Scripts\python.exe -m scripts.reconstruction --smoke`: 80×64 output, 20187.0 ms total, 41.85 ms adapter, real CUDA inference.
- **PASSED** `& .\.venv\Scripts\python.exe scripts\pose_diagnostic.py --help` and `& .\.venv\Scripts\python.exe -m scripts.pose_diagnostic --help`: both displayed CLI help.
- **PASSED** `git diff --check`: no whitespace errors. **PASSED** `git status --short --branch`: `main...origin/main`, with the eight Task 3.1 source, test and documentation files modified.
- **PASSED** repeated synthetic jobs through one resident CUDA worker: source/output 641×479; resized 320×239; padded 320×240; 44,319 generated pixels, all within the source mask, with source pixels preserved outside. Total/adapter milliseconds: cold 8454.0/45.6, warm 63.0/40.8 and 62.0/48.2. One load was 6109.0 ms including provenance hashes; one synthetic warm-up was 453.0 ms. Cleanup returned no warning. Timings are samples, not performance guarantees.
- **COULD-NOT-RUN** interactive camera/participant quality and usability trial: no consented participants or operator trial was available. Rerun `& .\.venv\Scripts\python.exe scripts\pose_diagnostic.py --index 0 --model lite --reconstruct` with consent and assess the live path.

Actual SHA-256: config `4FDEED49926E13B101C4DD9E193ACEC9E58677DFDB4BA49DD6A3A8927964E2A7`; checkpoint `FCCB7ADFFD53EC0974EE5503C3731C2C2F1E7E07856FD9228CDCC0B46FD5D423`; archive `F1B358CA24093B93A106183B98A3DEA6E8ED09F3B43EA7251EB2C81E7B4575F6`. Source revision `786f5936b27fb3dacd2b1ad799e4de968ea697e7`; selected archive revision and unresolved checkpoint terms are documented in Task 1.5 above. Python 3.12.10, PyTorch 2.12.1+cu132, CUDA 13.2, NumPy 2.5.4, OpenCV 5.0.0, FP32, cuda:0.

The following `pip freeze` records the tested environment, but is not a verified clean-install lock; the environment-pinning checkbox remains open until clean reproduction is verified.

```text
absl-py==2.5.1
aiohappyeyeballs==2.7.1
aiohttp==3.14.5
aiosignal==1.4.0
antlr4-python3-runtime==4.9.3
attrs==26.1.0
certifi==2026.10.23
cffi==2.1.1
cloudpickle==3.1.2
colorama==0.4.6
contourpy==1.4.0
cycler==0.12.1
easydict==1.9
filelock==4.2.4
flatbuffers==25.12.19
fonttools==4.68.0
frozenlist==1.8.0
fsspec==2026.9.0
hydra-core==1.3.8
idna==3.20
ImageIO==2.38.1
Jinja2==3.1.6
joblib==1.6.0
kiwisolver==1.5.1
kornia==0.9.0
kornia_rs==0.2.0
lazy-loader==0.6
lightning-utilities==0.15.3
MarkupSafe==3.0.3
matplotlib==3.11.2
mediapipe==1.2.2
mpmath==1.3.0
multidict==7.2.1
narwhals==2.28.0
networkx==3.7
numpy==2.5.4
omegaconf==2.3.1
opencv-contrib-python==5.0.0.93
packaging==26.3
pandas==3.1.1
pillow==13.0.0
propcache==0.5.4
pycparser==3.12
pyparsing==3.3.3
python-dateutil==4.0.0
pytorch-lightning==2.6.6
PyYAML==6.0.3
scikit-image==0.26.0
scikit-learn==1.9.1
scipy==1.18.1
setuptools==78.1.0
sounddevice==0.5.6
sympy==1.14.0
threadpoolctl==3.8.0
tifffile==2026.10.15
torch==2.12.1+cu132
torchmetrics==1.9.0
torchvision==0.27.1+cu132
tqdm==4.70.1
typing_extensions==4.16.0
tzdata==2026.6
yarl==1.25.1
```

## Task 3.2 — generated cache verification — November 15, 2026

The controller stores accepted generated pixels and a separate validity mask, retains old valid pixels on overlap, and applies them only under the current safe target. Synthetic movement checks verify fallback for newly uncovered target regions, live current-frame pixels at vacated positions, exact pixels outside the effect, and owned storage. Controller and mocked diagnostic checks exercise admission, rendering, and reset; worker tests verify that an active result is rejected after reset even if its key is reused. Malformed updates, failed results, scene/dimension changes, suppressed identity, and protected bystanders are covered without participant media.

| Check | Result | Evidence |
| --- | --- | --- |
| Deterministic cache correctness and existing suite | PASSED | `python -m unittest discover -s tests -v`: 151 tests passed, including movement, reset, overlap, ownership, suppression, and mocked operator integration. |
| Diagnostic help, script and module entry points | PASSED | Both requested `pose_diagnostic.py --help` and `-m scripts.pose_diagnostic --help` commands exited successfully. |
| Operator/controller checks after label adjustment | PASSED | 25 focused tests passed. |
| Git diff and working tree | PASSED | `git diff --check` returned zero; `git status --short --branch` showed the nine intended modified files on main. Git reported line-ending normalization warnings for two documentation files. |
| Current-change real CUDA execution | COULD-NOT-RUN | Not attempted: this cache change does not alter the inference adapter or worker contract, and historical Task 3.1 CUDA results do not verify it. |
| Live participant quality | COULD-NOT-RUN | No consented participant session was performed; schedule a static-scene live evaluation. |
| Human review | COULD-NOT-RUN | No human review was recorded; request review of the code and live output. |

Static-scene assumptions and manual camera-move reset remain necessary. Task 3.3 scheduling/status work and Task 3.4 blending/calibration remain open. The cache is synthetic output, not recovery of hidden scene content.

## Task 3.3 — November 15, 2026

| Check | Result | Evidence |
| --- | --- | --- |
| Full regression suite | PASSED | `python -m unittest discover -s tests -v`: 157 tests passed in 46.517 seconds. |
| Composition, movement, bystander protection, request identity and reset | PASSED | Deterministic controller and existing regression tests exercise current pixels, cached overlap, protected bystanders, stale successes/errors, newest pending work, active admission, unsupported thin masks and reset. |
| Current-frame age guard | PASSED with limits | A mocked late detector result was discarded before tracking and displayed a neutral screen. The 1,000 ms application-read limit is provisional; broader delayed/out-of-order diagnostic scenarios and calibration remain open. |
| Script/module help and CUDA smoke | PASSED | Both requested help entry points exited 0. The synthetic real CUDA smoke request completed in 19,438 ms total, 37.1 ms adapter time. |
| Resident CUDA scheduling | PASSED | A real worker accepted active request 1 while moved-target request 2 was pending, then accepted request 2; valid cache increased from 8,248 to 16,496 pixels. Remaining unsupported edge pixels stayed covered with unavailable status; worker cleanup returned no warning. A separate three-request resident worker check completed in 8,781, 47 and 31 ms, with clean shutdown. |
| Live movement and bystander trial | COULD-NOT-RUN | No operator and consenting participants were available. Verify the camera index, run `python scripts/pose_diagnostic.py --index 0 --model lite --reconstruct`, and observe slight movement, overlap, separation, another interaction, bystanders, statuses and responsiveness; record frame/time notes. Do not record participant media without explicit consent. |
| Human review and threshold calibration | COULD-NOT-RUN | No human review or measured threshold calibration was performed. Review output and test the age limit on the target hardware. |

The cache assumes a mostly static scene. Processing-resolution loss can leave thin edge pixels covered and report unavailable; no inferred scene content is ground truth. Historical Task 3.2 results above remain historical.

## Task 3.4 — investigation and preparation — November 15, 2026

| Check | Result | Evidence or next action |
| --- | --- | --- |
| Deterministic regression | PASSED | `.venv\Scripts\python.exe -m unittest discover -s tests -v`: 157 tests, 36.040 seconds, OK. Existing tests cover cache growth/overlap, current masks, bystanders, reset, unsupported thin masks, and bounded scheduling. |
| Diagnostic help | PASSED | Both script and module `pose_diagnostic --help` commands exited 0. |
| CUDA availability | PASSED with limits | PyTorch `2.12.1+cu132` reports `torch.cuda.is_available() == True`; this is not a Task 3.4 inference or visual-quality result. |
| Baseline, dilation and feather calibration, join and fidelity inspection | COULD-NOT-RUN | No consented participant footage or operator-led session was supplied. Capture only with explicit authorization and consent from everyone visible, and privately retain source, masks, and annotated results. No frame-level artifacts can yet be attributed. |
| Cached versus per-frame generation | COULD-NOT-RUN | No matching consented frame/mask sequence exists. The current still-image experiment does not replay the live cache policy; a bounded replay must first be prepared against the approved sequence. Use the same source frames, masks, timestamps, context, checkpoint, precision, and 320 processing size; stop at 20 frames or 15 minutes and record request count, runtime, memory, and sampling limitations. |
| Live diagnostic and human review | COULD-NOT-RUN | No operator or consented participants available; camera index is unverified. Run the documented `--index 0 --model lite --reconstruct` command only after confirming the index and arranging the session. |

The current defaults remain **provisional**, dilation 2 and feather 2 at 640×480;
no setting was selected from real evidence. Compare dilation 1/2/3 at feather 2,
then feather 1/2/3 at the selected dilation; verify at 640×480 and a second
supported resolution if available. Inspect outlines, detail, narrow gaps,
bystander clipping, hard reconstruction-to-black-feather edges, lost thin support,
and old/new cache joins. Separate generated flicker from boundary movement and
real scene motion. Record timestamps, scene and hardware settings, successes,
failures, and any private evidence location without including participant media.

The direct switch remains in place; no transition was tested or claimed better.
Only consider the approved 150 ms bounded transition experiment if the baseline
shows a need, and reject it for leaks, ghosting, smearing, invalid support, or
changes outside the effect. All nine Task 3.4 checkboxes remain open pending their
full evidence, including real-scene visual review. Hidden content is synthesized,
not recovered; the supported cache assumes a fixed camera and mostly static scene
and needs manual reset after a material scene change.

## Tasks 3.1 and 3.2 — completion and cache audit — November 16, 2026

Task 3.1's nine implementation items are verified. Task 3.2's cache audit found and fixed one pending-snapshot freshness defect. Human review, participant quality evaluation, and checkpoint terms review remain pending. Inputs were synthetic arrays and mocked capture/model data. No webcam was opened and no participant media was used.

### Reproduced environment and artifacts

Created a new ignored `E:\BitterVision\.venv-repro` using CPython 3.12.10 x64 and uv 0.11.2, with pip 26.3. The original `.venv` contains CPU-only PyTorch and lacks the full runtime. The verified environment uses an NVIDIA GeForce RTX 4050 Laptop GPU, 6,141 MiB total device memory, driver 616.92, PyTorch 2.12.1+cu132, torchvision 0.27.1+cu132, CUDA wheel runtime 13.2, and FP32 on cuda:0. NumPy is 2.5.4 and OpenCV is 5.0.0.

Expanded `requirements.txt` with OmegaConf, Kornia, PyTorch Lightning, and their transitive dependencies. Both requirements files together pin all 49 runtime distributions. Exact installed-version comparison passed for every pin, and pip was the only additional installed distribution. The CUDA constraint in the general requirements file protects the selected torch/torchvision versions during dependency resolution. The complete historical research environment was larger than the imported runtime requires.

The source revision and all three artifact hashes were reverified locally and match the Task 3.1 inventory above. The archive revision remains `05cb2be7f8dbe6ca7c6e78f4fc827a4b2baaa4a`. The model/runtime inventory is also recorded in `docs/TECHNICAL.md`.

Actual installation commands were run from the repository root. The final pip command also confirmed the CUDA requirements were satisfied after runtime installation.

```powershell
uv venv --python .venv/Scripts/python.exe --seed .venv-repro
uv pip install --python .venv-repro/Scripts/python.exe --index-url https://download.pytorch.org/whl/cu132 -r requirements-torch.txt
& .\.venv-repro\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv-repro\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu132 -r requirements-torch.txt
```

### Defect and regression coverage

While an active inference ran, a useful pending request was refreshed only when its target mask changed. Advancing camera frames with an unchanged mask therefore retained an older source image and timestamp. A new regression reproduced the failure before the fix. The controller now refreshes pending snapshots when source metadata advances, and the regression verifies the latest original frame reaches actual submission.

Added checks for malformed issued results preserving empty cache storage, and for mode-off retention followed by scene/dimension invalidation. Corrected the earlier malformed-cache loop to call admission directly. That loop had replayed already-consumed completions, which were discarded before validation. It now verifies rejection preserves existing accepted pixels and validity. Existing tests cover bystander protection, movement, overlap ownership, new interactions, source-coordinate conventions, stale results, reset epochs, failures, and bounded cleanup.

### Verification results

| Check | Result | Observed evidence |
| --- | --- | --- |
| Clean dependency install and exact pins | PASSED | 49 runtime pins match installed versions; `python -m pip check` reports no broken requirements. |
| OpenCV and NumPy checks | PASSED | Synthetic image conversion and dot product 112. |
| Pose initialization | PASSED | MediaPipe 1.2.2 created the Lite PoseLandmarker from the local asset. |
| CUDA computation | PASSED | CUDA 13.2 available; RTX 4050; synchronized tensor result 36. |
| Inpainting adapter | PASSED | `check_environment.py inpainting` returned an 80×64 synthetic output on cuda:0, FP32, 1,656.250 ms measured elapsed. |
| Full regression suite | PASSED | `python -m unittest discover -s tests -v` ran 160 tests in 40.255 seconds, OK. |
| Final reconstruction regressions | PASSED | After correcting the older admission test, `python -m unittest tests.test_reconstruction -v` ran all 31 reconstruction tests in 27.800 seconds, OK. Compilation and `git diff --check` also passed. |
| Script and module diagnostic entry points | PASSED | Both `scripts/pose_diagnostic.py --help` and `-m scripts.pose_diagnostic --help` exited 0. |
| Spawned worker smoke | PASSED | `python -m scripts.reconstruction --smoke` returned source-sized 80×64 output, 7,453.0 ms total and 58.524 ms adapter time; exit 0. |
| Real CUDA controller/cache integration | PASSED | Four accepted synthetic jobs, source 641×479, resized 320×239, padded 320×240. Valid cache grew from 21,301 to 32,041 to 42,781 pixels, then reset and repopulated to 21,301 pixels. |

The real controller run used one resident worker. Total/adapter milliseconds for accepted jobs were 9,281.0/65.300, 94.0/64.458, 109.0/68.147, and 110.0/87.085. Loading took 6,703.0 ms and the isolated warm-up took 563.0 ms. These are individual samples. They include application scheduling and do not establish live latency targets.

Array assertions verified generated support stayed within each request mask, source pixels outside generated support were preserved, current-frame pixels outside the effect remained exact, fallback stayed opaque, and overlapping accepted cache pixels were retained. The script refreshed the same-mask pending snapshot, disabled composition while retaining cache, reset immediately after submission, verified late work could not repopulate validity, then accepted fresh work. Worker shutdown returned no warning. Synthetic test driver and logs are retained locally under ignored `outputs/task31-verification/`.

A follow-up strengthened the real CUDA reset check by waiting for worker status `running` before resetting. It passed with the same cache-growth counts and clean shutdown. Accepted total/adapter samples were 8,125.0/72.096, 94.0/64.874, 94.0/68.802, and 94.0/65.918 ms, with one 5,719.0 ms load and 375.0 ms warm-up. The final machine-readable record is `outputs/task31-verification/cuda-cache.json`; the driver is `cuda_cache_check.py` in that directory.

PyTorch emitted an optional Triton FLOP-counting warning, and MediaPipe emitted feedback-manager notices. All listed checks exited successfully. Live participant output, static-scene calibration, visual quality, and human review remain pending under their existing task items.

## Task 3.3 — asynchronous perception integration — November 16, 2026

The reconstruction entry point now runs MediaPipe perception and CUDA reconstruction in separate spawned processes. Each worker has one active request, one replaceable newest pending request, and one completion. The main thread continues capture and UI event handling. Accepted perception retains an owned original source frame and metadata, which are used together through tracking, cover, reconstruction scheduling, and both preview panels.

A 1,000 ms provisional application-read age limit is enforced when a result is consumed and when a held comparison expires. Results with duplicate/out-of-order metadata or mismatched scene/dimensions are rejected before tracking. Controls invalidate pre-control perception and reconstruction work immediately. Reset advances scene generation and clears cache; mode and sensitivity changes retain same-scene accepted cache. Errors are visible and require reset to retry. Redraws contribute no new processed-frame or timing samples. Scenario intervals exclude queued frames captured before the scenario key.

### Software and real-model evidence

Used `.venv-repro` with the verified Task 3.1 runtime pins. No packages or dependency files changed. No webcam or participant trial was performed during the software checks below. Synthetic model checks use empty-color frames and constructed masks, providing no evidence of participant detection quality.

| Check | Result | Evidence |
| --- | --- | --- |
| Initial full regression | PASSED | 169 tests in 38.899 seconds. |
| Final full regression | PASSED | 170 tests in 36.557 seconds, including wrong-scene rejection and the held-comparison display changes. |
| Expanded focused regression | PASSED | 20 tests in 4.588 seconds, including asynchronous UI, existing diagnostic, and reconstruction diagnostic checks. |
| Final affected-path checks | PASSED | 36 worker, diagnostic, and operator tests in 7.749 seconds after the scenario-boundary and waiting-screen refinements. Compilation and whitespace checks passed. |
| Worker bounds/lifecycle | PASSED | Spawned synthetic engines verify source ownership, strict ordering, newest-pending replacement, obsolete-epoch rejection, model/invalid-output failures, explicit retry, process-start failure, timeout, and blocked shutdown. |
| Frame pairing and controls | PASSED | Delayed source markers remain paired with tracking/interaction/cover metadata; UI redraws continue between results. Mode, reset, and sensitivity changes invalidate work. Duplicate and wrong-scene completions never reach tracking. Stale observations and expired held comparisons show the neutral screen. |
| Real MediaPipe process | PASSED | Three 641×479 synthetic sources returned aligned metadata and exact owned source pixels. Inference/observed request ages were 32.643/4,586.942, 17.552/33.606, and 16.814/37.614 ms. The cold request exceeds the freshness limit and would be rejected by the live UI; resident sources are processed normally. Cleanup returned no warning. |
| Real CUDA cache/controller | PASSED | Accepted source-sized results grew validity 21,301 → 32,041 → 42,781 pixels. Reset while worker status was running rejected old work, then fresh work repopulated 21,301 pixels. Existing overlap pixels, exact pixels outside the effect, and opaque fallback were asserted. Cleanup returned no warning. |
| Diagnostic entry points and dependency consistency | PASSED | Script/module help exited 0; pip check found no broken requirements. |

The real CUDA controller run's accepted total/adapter times were 12,907.0/111.519, 157.0/106.880, 141.0/94.699, and 188.0/158.626 ms. These are individual synthetic samples on the existing RTX 4050 environment, collected while other software checks were running. They do not establish integrated hardware performance targets. MediaPipe feedback-manager notices and PyTorch's optional Triton FLOP-counting warning did not prevent successful checks.

The new worker and UI regressions are in `tests/test_perception_worker.py`. Existing reconstruction diagnostic tests now inject the asynchronous boundary explicitly. Local verification scripts and logs are under ignored `outputs/task33-verification/`; the reusable synthetic CUDA controller driver remains under `outputs/task31-verification/`.

### Live participant completion

An operator-led camera session ran through the normal script entry point with camera index 0, DirectShow, Lite, and `--reconstruct`. Recording and still saving were disabled. The app exited cleanly with 851 captured frames, 778 accepted processed frames, 57 replaced pending frames, zero stale frames/comparisons, and 15 worker-discarded completions. There was no cleanup warning or application error. The last 120 application-read-to-submit samples had latest 285.55 ms and p95 396.88 ms. This p95 exceeds the provisional 250 ms PRD target; integrated performance tuning remains Task 3.6. These application timestamps exclude sensor buffering and physical screen latency.

No scenario intervals, hug confirmations, or reconstruction requests were logged in that session. The operator supplied no qualitative scenario observations and explicitly ended live testing for now. The remaining Task 3.3 participant-trial checkbox stays open until a session verifies slight movement during a hug, cached/unreconstructed overlap, separation, a new interaction elsewhere, bystander preservation, and status transitions. The camera is released. Text logs remain under ignored `outputs/task33-verification/live.stdout.log` and `live.stderr.log`; no participant images or video were saved. The README describes the remaining scenario keys and frame/time notes. Human review and calibration remain pending.

## Task 3.4 — boundary implementation and calibration tooling — November 16, 2026

Implemented generated-background feathering and an explicit local capture/replay/review workflow. Default dilation/feather remain 2/2 pending participant calibration. The normal gesture-triggered entry point retains its detection rules and accepts explicit `--dilation` / `--feather` values.

### Boundary and cache behavior

Reconstruction now requests the entire current, guarded positive-alpha support, including the outward feather band. Opaque target pixels require alpha exactly one. Accepted cache pixels blend with the original current source through alpha; invalid support keeps the existing cover. Replacement/fallback masks and status checks cover the full effect support. Outside-effect pixels remain exact, bystander guards remain enforced, and first-accepted cache pixels retain precedence on overlap. No temporal averaging, accumulated target-mask union, or timed reveal was added.

Alpha validation rejects non-finite, out-of-range, complex, or nonnumeric values and nonopaque interiors before cache state changes. Updated tests construct consistent moving core/alpha masks and verify feathered generated pixels, opaque interiors, missing-band fallback, truthful status, stable overlap, reset, and non-target preservation.

### Tooling and automated evidence

`scripts/boundary_calibration.py` supports explicit `capture`, `replay`, and `review` commands. Capture uses production perception/tracking and saves only after the operator presses c with a reliably tracked selected pair. It stores original PNG frames, float32 NPZ masks, and versioned JSON observations/timestamps under ignored `outputs/task34/`. No pickle loading is used. Manual-pair activation is explicitly labeled and still applies production trust and bystander protection rules.

Replay shares exact recorded source indices and observations across dilation, feather, and cached/per-frame variants. Each invocation uses at most 20 source frames and a maximum 900-second processing deadline, with bounded worker/memory-sampler cleanup afterward. Reports retain per-frame cover/result/mask artifacts, generation coverage, request count, timings/provenance, sampled device-wide memory, per-request framework allocation/reservation peaks, and shared opaque-interior generated-pixel differences. Local review supports cover/result comparison, a direct-switch preview, frame navigation, and operator selection. Selecting a variant does not automatically certify quality or change defaults.

| Check | Result | Evidence |
| --- | --- | --- |
| Boundary/controller and initial tool regressions | PASSED | 22 tests in 7.104 seconds. |
| Full regression suite | PASSED | 177 tests in 53.247 seconds. |
| Final full regression suite | PASSED | 180 tests in 110.749 seconds, including capture, local review, and the native-window cleanup regression. |
| Capture and local-review checks | PASSED | Seven calibration tests in 3.995 seconds, including preview-only saving suppression, explicit start, exact original-source saving, manifest/mask round trip, resource release, and operator-selection persistence. |
| Final focused checks | PASSED | 25 calibration/controller checks in 12.027 seconds after fixing the native-window close path. |
| Real CUDA comparison | PASSED | Three identical synthetic 640×480 inputs produced one cached request and three per-frame requests using the real spawned generator. Source indices matched; model/provenance checks and worker cleanup passed. |
| Normal CUDA worker entry point | PASSED | `python -m scripts.reconstruction --smoke` returned an 80×64 output, 17,796.0 ms total and 144.330 ms adapter time; exit 0. |
| CLI, compilation, dependency and whitespace checks | PASSED | Normal diagnostic script/module help and calibration help passed; pip check found no broken requirements; compilation and git diff checks passed. |

The real synthetic comparison report is retained locally at `outputs/task34-verification/synthetic-session/replays/20261116-214119-9e2175/report.json`. Cached elapsed time was 16.547 seconds including cold worker/model startup; per-frame elapsed was 0.969 seconds using that resident model. These totals have different startup conditions and cannot establish a throughput advantage. The first request reported 10,797.0 ms loading, 1,312.0 ms warm-up, and 132.826 ms adapter time. Its framework allocation/reservation peaks were 281,010,688 / 337,641,472 bytes. Device-wide sampling at 250 ms observed at most 1,833 MiB used and at least 4,088 MiB free across 55 samples; short peaks can be missed. Identical synthetic inputs do not establish participant quality or a real-scene flicker improvement.

### Participant evidence and remaining limitations

The user selected a new consented local recording and operator-only visual review. A camera-index-0 DirectShow calibration preview was opened after the software checks. It was closed before c was pressed, so no participant recording was saved. Native close exposed a duplicate-window-destruction exception after camera/worker release. The cleanup now handles an already destroyed window, and a focused regression covers native property/destroy errors. The user explicitly deferred recording and requested the tools be completed now. The camera session is ended; capture and local review remain pending. No calibrated radii or visual-quality success is claimed.

Known limitations include conservative downsampling/restoration losing thin generated support, resulting cover pixels, nearest-neighbor prediction boundaries, possible joins between independent generated extensions, provisional mask morphology, and the static-scene cache assumption. Unseen content is synthesized rather than recovered. Actual lines, textures, shadows, body outlines, and bystander boundaries still need local participant-output review. The direct switch remains the default. The conditional 150 ms reveal experiment will be considered only if the baseline review identifies a need, with tests and local review before adoption.

In the real synthetic comparison, the 8,256-pixel opaque core was generated, with 9,338 valid effect pixels and 14 remaining fallback pixels in the feather support. Status therefore stayed incomplete. Both cached and per-frame modes had zero shared-interior change on the identical inputs. This establishes reusable implementation behavior and request reduction, while real-scene stability improvement remains unmeasured.

## Task 3.5 — recovery implementation and Task 3.4 code audit — November 16, 2026

Completed the software recovery work using the user's selected manual in-app camera reopen and software-only validation approach. Physical camera reconnection, lighting/moving-object trials, participant recording, calibration, and human review remain deferred. No camera was opened or participant media used during this task. All image inputs were synthetic.

### Implemented recovery

Reconstruction mode now retains a responsive unavailable screen after initial-open/read failure. The c key makes one same-index reopen attempt through the existing backend order, releasing the prior capture and invalidating scene-bound cache, tracking, evidence, interaction, perception, and reconstruction before recovery. Frame IDs/read times remain increasing. The r key advances scene state, clears background validity and explicitly retries inference. Automatic dimension changes and camera recovery preserve model failure latches.

Both workers use shared confirmed-exit teardown with termination/kill escalation. Failed process startup is handled without joining an unstarted process. Replacement queues/processes are created only after confirmed exit. A surviving process blocks new inference, including after reset, until exit can be confirmed. The bridge owns teardown/replacement; the main thread signals shutdown and observes its bounded result. Current reconstruction failures latch across new interactions and scene keys; obsolete inference successes/errors remain discarded. Existing trusted cover/cache and bounded tracking release remain available.

Added operator help for c and the required r reset after camera/scene adjustment. Inspected a synthetic operator render to verify the added help remains readable. Native camera open/read calls remain driver-dependent and were mocked for this task's tests.

### Task 3.4 audit and fix

The prior Task 3.4 implementation, boundary safety, cache ownership, recording round trips, replay comparison, and native-close paths were rechecked. The replay helper previously called the controller before checking its deadline; an expired budget could therefore submit one unnecessary inference. It now checks after mask preparation and immediately before controller updates. Regressions cover an already-expired deadline and expiry during cover preparation, preserving prior output without worker submission. The six visual/calibration checklist items remain open; their whole wording requires the deferred local scene review.

The synthetic real CUDA comparison still issued one cached request and three independent per-frame requests on the same three sources. Adapter-time sums were 222.856 ms and 776.025 ms respectively. The report is `outputs/task34-verification/synthetic-session/replays/20261116-222512-b1548e/report.json`. Cold startup is reported separately within the first request's total timing. Identical synthetic sources establish software behavior and request reduction, while real-scene visual stability remains unmeasured.

### Verification

| Check | Result | Evidence |
| --- | --- | --- |
| Full regression suite | PASSED | 190 tests in 111.592 seconds. |
| Worker/controller/calibration checks | PASSED | 40 tests in 102.065 seconds, including injected memory exhaustion, process-start failure, explicit retry, cache/reset behavior, and existing calibration checks. |
| Interaction/cover/operator checks | PASSED | 63 tests in 5.912 seconds, including timestamp-based loss/release and safe current-frame covering. |
| Final focused recovery/calibration checks | PASSED | 20 tests in 10.496 seconds after unavailable-screen throttling and deadline refinements. |
| Surviving-process protection | PASSED | Controlled process doubles keep terminate/kill ineffective. Both workers reject new submissions and reset cannot launch a second process while the old one remains alive. |
| Camera recovery entry point | PASSED | Mocked initial failure, repeated manual reopen failure, read failure, successful same-size reopen, and an old reconstruction already in flight. Old results cannot populate the new scene. |
| Synthetic lighting/moving background | PASSED | Changed source brightness and a moving background patch stay exact outside current effect. Existing generated pixels remain static until explicit reset, which clears validity and restores cover while new work is pending. |
| Real CUDA obsolete-result/reset/restart | PASSED | Accepted only requests 2, 4, and 5 after invalidating active requests 1 and 3; resident process reuse, source preservation, confirmed cleanup, and immediate fresh-worker initialization passed. |
| CLI/dependency/compilation/whitespace | PASSED | Diagnostic script/module and calibration help, pip check, compilation, and git diff checks passed. |

The real CUDA recovery check used 641×479 sources and produced 43,581 generated pixels per accepted result. Total/adapter milliseconds were 25,453.0/278.288 for the current scene after invalidating the cold active job, 469.0/201.149 for fresh work after a resident same-key reset, and 18,359.0/224.442 for a new worker after confirmed shutdown. The first sample includes waiting for obsolete cold work to finish serially. These are individual samples collected alongside software checks, providing no full-pipeline performance guarantee. The test driver, machine-readable results, logs, and synthetic operator render are under ignored `outputs/task35-verification/`.

Memory exhaustion was injected as `torch.cuda.OutOfMemoryError`; actual GPU exhaustion was not induced. Camera opening/read results were mocked; physical backend stalls and real scene changes remain unmeasured. The source-coordinate contract supports identity transforms only and rejects unsupported conventions at its boundary.

The first worker-focused run exceeded the existing 10-second synthetic-child test wait during Windows/PyTorch startup. The test wait is now bounded at 30 seconds, while production's 120-second timeout remains unchanged. Timeout tests wait for the child to start and block before forcing expiration, so they exercise active-job cleanup. Subsequent focused and full suites passed. Third-party optional Triton warnings remained informational.

### Completion boundary

Task 3.5's ten implementation/check items have software evidence, with synthetic scene changes and injected failures labeled above. Physical operating-envelope validation and human review remain pending. Task 3.4 remains 3/9 checked, with all six visual/calibration items awaiting actual recording/review. No recorded participant evidence or calibrated boundary setting was fabricated.

## Task 3.6 — pipeline measurements and Task 3.5 audit — November 17, 2026

Implemented the user's approved software-fixture measurement plan. No camera
was opened and no participant media was processed or saved. Recording, physical
scene validation, representative detection/quality, and human review remain
deferred. The normal production defaults remain Lite, 320-pixel LaMa long side,
FP32, and dilation/feather 2/2. No target or scope revision was approved.

### Method and environment

The local `.venv-repro` environment used Python 3.12.10, MediaPipe 1.2.2,
PyTorch 2.12.1+cu132/CUDA 13.2, NumPy 2.5.4, OpenCV 5.0.0.93, and the RTX 4050
Laptop GPU. LaMa source/checkpoint remain the pinned Task 3.1 artifacts; each
successful result records hashes, precision, device and process provenance.
No dependencies changed. Cases ran sequentially without simultaneous test runs.

```powershell
& .\.venv-repro\Scripts\python.exe -u -m scripts.benchmark_pipeline --mode suite --output outputs/task36-verification/measured
```

The deterministic source offers a 640×480 profile at 30 fps, with approach,
sustained hug geometry, movement, separation and a bystander interval every
minute. Controlled cases inject pose/mask observations but use production
tracking, interaction rules, cover, controller/cache, spawned CUDA inference,
and native OpenCV windows. They exclude MediaPipe estimation cost. Resolution
cases share the offered source/observations/settings, although backpressure
changes delivered ticks. The real-MediaPipe synthetic control found no people;
its reconstruction and event delays are unmeasured, not zero.

Application age runs from completed source read to submission/event pumping,
excluding sensor buffering and physical screen presentation. Distinct rate uses
first/last processed submission, with a separate whole-run rate in JSON.
Redraws do not count as new frames. Quantiles below are conservative 1 ms
histogram upper bounds over the full run, including startup. Device-wide memory
was sampled at 250 ms and can miss brief peaks; framework peaks are per request.
Framework peaks reset after warm-up and exclude transient loading/warm-up
allocations; device sampling includes that interval.

### Sequential resolution comparisons

| Case / requested duration | Delivered reads | Distinct processed | Processed/s | Age p95 (ms) | Cover p95 (ms; samples) | Request-to-usable p95 / max (ms) | Accepted results |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Real MediaPipe synthetic control / 30 s | 845 | 695 | 26.64 | 88 | Unmeasured | Unmeasured | 0 |
| Controlled 256 / 60 s | 997 | 988 | 16.54 | 172 | 78; 2 | 439 / 438.1 | 19 |
| Controlled 320 / 60 s | 989 | 979 | 16.40 | 169 | 62; 1 | 514 / 9,015.6 | 20 |
| Controlled 512 / 60 s | 1,000 | 984 | 16.48 | 173 | 65; 1 | 8,978 / 8,977.8 | 17 |

The histogram upper bound may exceed an exact maximum by less than 1 ms.
Successful validated resident request p95 was 312/392/484 ms at 256/320/512
using the baseline's process-group heuristic. First confirmation-to-replacement
was 9,014.3 ms at 320 and 8,980.5 ms at 512, missing the provisional roughly
3-second startup target. An aggregate request p95 can hide that miss (as at
320); startup and first-event delays must be reviewed separately.

At 256, one confirmation ended before replacement; a later confirmation reused
the now-resident process and reached replacement in 354.1 ms. Its first accepted
result took only 203 ms despite a 9,531 ms process load and 1,547 ms warm-up.
That is not a successful cold-start latency measurement. The original baseline
summary field `cold_reconstruction_validated_ms` meant first accepted per PID
and misclassified this resident result. Instrumentation was corrected after
the baseline: actual engine request index now identifies cold/resident work,
first accepted per process is separate, and unavailable indices are labeled
unknown. Original evidence is preserved with this limitation explicitly noted.

| Controlled size | Sampled device peak used / minimum free (MiB) | Framework peak allocated / reserved (bytes) |
| --- | --- | --- |
| 256 | 2,177 / 3,744 | 252,877,824 / 268,435,456 |
| 320 | 2,248 / 3,673 | 281,010,688 / 337,641,472 |
| 512 | 2,422 / 3,499 | 391,945,216 / 520,093,696 |

The device reported 6,141 MiB total. These are device-wide observed samples,
including other processes, and leave substantial sampled headroom in these
fixtures. They do not establish headroom under representative full detection or
other concurrent workloads. Lower resolution produced no material throughput
gain in this single comparison; no model, scheduling, resolution, or quality
tradeoff was adopted from these data.

### Ten-minute soak and recovery controls

The 320-pixel native-window soak completed in 600.319 seconds including cleanup,
delivering 10,391 reads and 10,368 distinct processed frames: 17.29 updates/s.
It recorded 15 confirmations and 82 accepted/displayed reconstructions.
Application-age median/p95/max were 128/155/213.35 ms; confirmation-to-cover p95
was 82 ms across 15 events. Request-to-usable median/p95/max were
293/471/8,765.59 ms. Confirmation-to-first-replacement p95 was 8,765 ms, again
missing the roughly 3-second target. Valid same-scene cache can satisfy later
confirmations immediately, so this distribution mixes cold and cache reuse.

All observed active/pending/completion slots stayed at or below one. Full
30-second age-p95 windows ranged 143–194 ms, with first/last full windows
154/145 ms; input age did not steadily grow. Maximum sampled controller pending
age was 187.7 ms. The perception worker recorded 14 pending replacements and
one discarded completion. Reconstruction completed 92 jobs, discarding eight
obsolete completions; the controller replaced 70 pending snapshots. Final
workers reported all slots empty. Sampled GPU peak/minimum-free remained
2,248/3,673 MiB, with framework peaks matching the 320 case.

Scripted controls exercised reset at 100/340 s, disable/re-enable at 160/163 and
460/463 s, and synthetic same-index camera reopen at 220 s. This is no evidence
of physical camera reconnection. The original request-ID-7 fault did not fire
because pending IDs can be superseded. The soak therefore verifies controls and
sustained bounds, not an injected inference failure. The harness was corrected
to inject once on its third actual engine invocation, with a shared flag across
restarts. It now fails a fault case unless injection, explicit reset, and fresh
accepted reconstruction all occur; queue-bound violations and early exit also
fail a case.

A separate 60-second corrected fault case injected `OutOfMemoryError` without
attempting an allocation and performed explicit reset. It correctly exited 1
because separation/expiry preceded a fresh accepted result. This is incomplete
recovery evidence, not a passing trial. A 90-second check allows a subsequent
interaction to verify recovery; its result is recorded below.

The 90-second corrected check passed (exit 0, 90.346 seconds with cleanup):
1,497 reads, 1,484 distinct processed frames, one injected reconstruction error,
explicit scripted r reset, and three accepted/displayed results. A fresh result
was accepted in the next interaction after failure, from a restarted worker.
The report records `fault_exercised`, `explicit_fault_reset`, and
`fault_recovered` all true, with every queue bound respected. Actual request
indices correctly distinguish the accepted 13,500 ms cold request from two
281 ms resident requests; the first accepted result after restart was resident
because that process's first work had become obsolete. This verifies recovery
and classification, without changing the observed cold-start target miss.

### Precision investigation

The isolated local probe completed its FP32 baseline at 320×240 in 551.655 ms.
FP16 autocast then failed with `RuntimeError` from cuFFT: the model attempted
half-precision FFT on signal shape [30, 40], whose dimensions are not powers of
two. Compatibility is false; precision was not adopted and no output-error or
quality comparison is claimed for the failed operation. Load/baseline failure
is reported separately from incompatibility and exits nonzero. No upstream FFT
implementation, architecture, checkpoint, or production precision was changed.

### Task 3.5 audit and evidence locations

Both workers now clear active-job metadata only after confirmed final teardown.
Existing cleanup assertions check empty active slots. A new spawned-process
regression forces quarantine, verifies retry cannot replace a surviving process,
confirms its exit, then explicitly resets and processes a fresh source.
Physical camera/lighting/moving-background and participant checks remain open.

Numeric event traces and summaries are under ignored
`outputs/task36-verification/measured/20261117-110443-691583/`, with the suite log
at `outputs/task36-verification/suite.log`. Native/headless smoke runs are under
`native-smoke/` and `smoke/`; corrected failure/recovery cases are under
`recovery/` and `recovery90/`, in the same verification root. No media is stored
by the benchmark. Reusable measurement code and regressions are tracked.

Task 3.5 retains ten checked software items. Task 3.6 has seven qualified
software items checked; representative full-pipeline measurements,
quality-dependent tuning, and representative PRD validation remain open.
Task 3.4 remains 3/9 with all six visual/calibration checks deferred.

### Final software verification

| Check | Result | Evidence |
| --- | --- | --- |
| Full regression suite | PASSED | `python -m unittest discover -s tests -v`: 201 tests in 54.484 seconds, exit 0. Log: `outputs/task36-verification/tests.log`. |
| Metrics/benchmark regressions | PASSED | Empty/overflow histograms, redraw deduplication, confirmation/usable-display boundaries, bounded windows/memory, fixture alignment, slot violations, first-accepted resident classification, once-only executed-call fault, and probe load-failure reporting. Included in the full suite. |
| Task 3.5 audit | PASSED | Existing recovery/lifecycle tests plus quarantined real-child exit/reset/restart and closed-worker active-slot assertions. Included in the full suite. |
| Native/headless smoke and measurements | PASSED | Three-second native and twelve-second headless smokes; sequential baseline suite and 600-second soak exited 0. Corrected 90-second fault/recovery case exited 0; incomplete 60-second case is labeled above. |
| CLI, compilation, dependency and whitespace | PASSED | Benchmark and diagnostic help, `compileall -q scripts tests`, `pip check` and `git diff --check`, exit 0. |

Optional Triton and MediaPipe notices, and the expected experimental complex-half
warning during the failed precision probe, did not prevent the listed checks.
No source changes were committed automatically. Runtime outputs remain ignored.

## Task 3.7 — validation tools and Task 3.6 audit — November 17, 2026

Implemented the approved normal-detector capture/local-review/report workflow.
The user selected three participants, two sessions totaling at least ten positive
and twenty negative events, tuning fixes followed by independent evaluation, and
private local retention until manual deletion. Participant readiness and actual
near/far distances, lighting and anonymous clothing descriptions have been
requested before camera launch. No participant trial or new camera session has
occurred during software implementation; all current image evidence is synthetic.

### Task 3.6 debugging

A targeted reproduction replaced the diagnostic runner with a completed empty
run. The prior 60-second controlled benchmark returned status 0 with zero
processed frames, confirmations and accepted results. It now returns status 1
with explicit validation failures. Every case needs two distinct processed
submissions; controlled cases of at least 60 seconds additionally require
confirmation and displayed reconstruction. Short startup smokes and legitimate
no-person real-MediaPipe controls do not require positive events. Existing
baseline cases retain their evidence: they contained processed frames and the
controlled comparisons/soak displayed reconstruction.

Recovery is now observed before the duration check, so a fresh accepted result
at the deadline satisfies recovery. A regression covers that boundary. A
summary-write failure now closes the numeric event stream, avoiding a leaked
Windows file handle during cleanup. Timing target misses remain unchanged;
benchmark process success is not a claim that every performance target passed.
The existing GPU sampler's 250 ms interval is its configured wait; query overhead
can extend actual spacing and short memory peaks can be missed.

### Recording and local evidence

Capture uses the normal MediaPipe, tracker, interaction rules, cover, cache and
CUDA worker. v explicitly starts/stops recording, n advances cases while stopped,
and normal controls remain available. Source/comparison sampling is capped at
10 Hz per stream; a writer has at most two waiting owned samples. Recording
starts without requiring a detected pair so missed detections can be preserved.
Pre-recording sources cannot enter the clip. Clips stop at 60 seconds, sessions
at 20 minutes, and exit during recording preserves an incomplete clip. Media
write/observation failures stop recording; bounded writer teardown failure marks
the recordings incomplete. Best-effort manifests preserve the failure where
storage remains writable. Global telemetry/storage failure can still end the
application through its error/cleanup path.

Frames retain read timestamps, source IDs/dimensions and scene generation.
Each saved comparison also retains its exact original PNG through
`paired_source_path`, independently of the raw capture sampling schedule; both
arrays are owned within the same bounded writer item.
Processed observations retain actual sensitivity, state, confirmation generation,
pair/trust, status and replacement/fallback counts. Git revision/dirty state and
a runtime/dependency fingerprint identify the source; accepted model provenance
remains in numeric metrics. Settings freezes require a full reviewed primary
tuning set at one setting and unchanged runtime. Evaluation requires that freeze,
initializes its sensitivity and rejects changed runtime/settings. A freeze does
not certify output quality. Failure injection is restricted to the validation
failure scenario, occurs on actual work, and never allocates excessive memory.

Local review provides source/output switching, playback, frame stepping,
annotation boundaries and pass/fail/unmeasured outcomes with human attribution.
Reports exclude incomplete, missing-media, unreviewed and unmeasured evidence.
Reviewed failures stay in denominators. One confirmation can satisfy one event;
extra confirmations are false positives. Precision/recall and negative false
triggers/minute have explicit denominators; auxiliary controls stay outside
primary event metrics. Tuning/evaluation reports remain separate. Exports are
timestamp-resampled MJPG review clips, never throughput evidence. No assistant
inspection or external upload of participant images is part of this workflow.

### Software verification

| Check | Result | Evidence |
| --- | --- | --- |
| Full regression suite | PASSED | Initial 217 tests in 56.830 seconds; final `python -m unittest discover -s tests -v` after exact source pairing: 217 tests in 55.671 seconds, exit 0. Logs: `outputs/task37-verification/tests.log` and `tests-final.log`. |
| Benchmark audit and metrics | PASSED | Empty-run failure, expected milestone requirements, valid negative/short controls, recovery at deadline, summary failure cleanup, and existing cold/resident/invalidation/bounds checks. |
| Recording, review and reports | PASSED | Preview-only suppression, metadata/pixel ownership, pending pre-record rejection, two-item queue saturation/drop counts, media failure, bounded blocked writer, interrupted clips, local review/annotation, timestamp-gap export, path confinement, event matching/denominators, exclusion, settings changes, full tuning freeze and runtime mismatch before camera launch. |
| Callback integration | PASSED | Existing mocked full diagnostic checks now assert capture/processed/control callbacks, matching source metadata and source dimensions across all 27 iterations; existing defaults/cleanup still pass. |
| Final real CUDA recording integration | PASSED | A 60-second controlled-observation headless run exited 0 in 60.317 seconds including cleanup: 948 delivered reads, 933 processed frames, 2 confirmations and 20 accepted/displayed reconstructions. Saved 402 raw original, 400 exact paired-original and 400 comparison PNGs, zero recording drops, bounded pipeline queues and clean writer shutdown. All 400 paired originals exist; all 395 pairs overlapping raw samples match by SHA-256. |
| CLI, compilation, dependencies and whitespace | PASSED | Capture/review/report help, `compileall -q scripts tests`, `pip check`, and `git diff --check`, exit 0. |

The final CUDA recording smoke uses injected observations and real local reconstruction.
Its application-age p95 upper bound was 175 ms; this is a correctness smoke with
recording overhead and headless submission, not representative latency evidence.
The two first-replacement samples were 14,426.6 ms for cold startup and 77.7 ms
for a later confirmation reusing valid cache. The cold request itself reported
14,329 ms validated time. This is another explicit miss of the roughly three-second
startup target; cache reuse must not obscure it.
An earlier pre-pairing smoke processed 958 frames, displayed 21 accepted results,
and saved 819 raw/comparison samples without drops. It had two confirmations end
without replacement before a later event received resident results; that later
354.1 ms sample was not cold-start performance. Both traces are retained.
The synthetic session, driver and logs are under ignored
`outputs/task37-verification/`; the machine-readable summary is `cuda-smoke.json`.
The final trace is `cuda-smoke-3b18fe/` with log `cuda-smoke-final.log`; the earlier
trace is `cuda-smoke-af5e8d/`. Exact original pairing was added after review found
that independent raw/comparison sampling could omit a comparison's original.
The first focused run found an incorrect test fixture field and floating-point
rounding adding one exported frame; both were corrected before passing checks.

### Completion and Check-in 3

Task 3.6 remains 7/10: representative full detection/reconstruction measurement,
quality-dependent tuning and representative PRD target evidence remain pending.
Task 3.7 is 2/9: current PRD/technical documentation and AI disclosure are updated.
Participant scenario evidence, reviewed success/failure clips, no-empty-scene
demonstration, human Check-in review, and submission are not claimed.
`docs/checkins/2026-11-22.md` is a concrete draft with actual software evidence,
startup misses, unresolved participant quality, and explicit pending review and
submission fields. The deadline remains November 22, 6:30 PM PHT. No external
message or Git commit was made. A team member must review/post the draft and
record the submission timestamp/reference before the final checkbox is checked.

## Two-person tracking and partner visibility — November 24, 2026

**Scope:** operator/debug visibility of two tracked participants and a data-gated
detector trial. Hug thresholds, arm/proximity cues and hold duration were not changed.

### Evidence source and replay definition

A private local OBS recording of an operator session, supplied by a team member,
was reviewed on the operator PC. No footage, frame or extracted image was
committed or sent to an external service; review frames lived only in a
temporary scratch folder and were deleted afterwards.

**Screen-crop replay** (not a camera stream): every sixth frame of the 60 fps
recording, crop the visible original panel x=[141,621), y=[279,639), resize to
640×480 with OpenCV's default `INTER_LINEAR`, and run the model in VIDEO mode at
timestamp = frame/60 s through the production `adapt_result` →
`ParticipantTracker` → `HugEvidenceCalculator` (High preset) → `InteractionMachine`.
Debug skeletons and the desktop are never fed back into detection. Before/after
runs use identical frames and timestamps.

**Caveat:** this input sits at a detection knife-edge. Resizing the same crop with
`INTER_AREA` instead gives 43/70 eligible-pair samples in [16,23) s rather than 0/70.
Replay counts compare configurations; they do not predict live webcam performance.

### Stage A diagnosis (Lite, baseline code)

| Interval | ≥2 raw poses | Eligible pair | New IDs | Ambiguous | Finding |
|---|---|---|---|---|---|
| [8,16) apart → approach | 65/80 | 62/80 | 2 | 7 | IDs stable; 0.1–0.2 s dropouts recover the same ID. Operator nevertheless said SEARCHING / TRACKING UNCERTAIN. |
| [16,23) contact | 0/70 (51 one, 19 zero) | 0/70 | 1 | 0 | Detector returns at most one pose; association cannot supply the second person. |
| [40,50) side by side → contact | 30/100 | 19/100 | 3 | 1 | 40.4–41.8 s: second torso rejected 9× (hips at y≈419/480, hip presence 0.16–0.53). 42.2–48.8 s: one pose only. |

- Confirmed ID swap (frames checked by eye): in the one-pose window, ID 2
  (white shirt, x≈366) was assigned to the shirtless participant at 46.6–46.9,
  47.2–47.3 and 48.0–48.8 s. In the source recording, 0:01/0:05 showed
  color-only changes (slot colors), not ID changes.
- Longest partner dropout: ≈7.1 s from 15.9 s; 6.7 s from 42.2 s.
- An automatic saturation-based clothing check proved unreliable on this
  washed-out crop and was not used as evidence; swaps were judged from position
  and visual review.

### Detector and tracker experiments (identical replay)

| Configuration | [8,16) pairs | [16,23) pairs | [40,50) pairs | New IDs (3 windows) | Near-duplicate torsos | Inference p50 / p95 |
|---|---|---|---|---|---|---|
| Lite, confidence 0.5 (baseline) | 62/80 | 0/70 | 19/100 | 2 / 1 / 3 | 5 / 0 | ≈20–60 / 40–85 ms |
| Lite, detection+presence 0.3 | 69/80 | 0/70 | 32/100 | 4 / 3 / 3 | 4 / 0 | ≈50 / 80–88 ms (noisy) |
| Full float16 v1, 0.5 | 48/80 | 0/70 | 7/100 | 3 / 0 / 7 | 2 / 0 | 61–69 / 91–108 ms |
| Lite, tracker `base_gate` 0.4 | 62/80 | 0/70 | 19/100 | 3 / 3 / 6 | — | — |
| Lite, tracker `lost_timeout` 1.0 / 2.0 s | 62/80 | 0/70 | 19/100 | 2 / 0 / 3 | — | — |

Full model: `pose_landmarker_full.task`, official float16 v1 from
`storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/`,
9,398,198 bytes, SHA-256 `5134A3AAD27A58B93DA0088D431F366DA362B44E3CCFBE3462B3827A839011B1`,
stored in ignored `.models/`. Inference timings are wall-clock on a shared,
busy laptop and vary between runs.

Pre-agreed adoption criteria: [16,23) pairs ≥ 20/70 or [40,50) ≥ 30/100;
duplicates not increased; ≥5 gained frames verified as two people; no new
confirmed swap; inference p95 ≤ 100 ms.

- **FAILED — Full:** fewer pairs in every window, more new IDs, p95 108 ms.
- **FAILED — Lite 0.3:** gained pairs are two well-separated people (x≈290 vs ≈490),
  but the one-pose window produced a larger swap (ID 1 on the white-shirt
  participant for 22 samples at 43.9–45.0 s, versus 15 swapped samples at baseline)
  and more new IDs.
- **Rejected — tighter association gate:** fragments IDs and does not stop the swap.
- `lost_timeout` 1–2 s: no effect on the swap (partner last seen 3.3 s earlier).
- **Decision: no detector or tracker change was adopted.** Overlap defeats
  detection on this footage from ≈15.8 s and ≈42.2 s onward.

### Implemented change

- `scripts/pose_diagnostic.py`: with tracking, skeleton and label colors follow
  the persistent track ID (six-color palette); ambiguous/unavailable
  observations are thin gray. Labels carry the status word and a dark outline and
  are kept inside the frame. A seen-but-rejected torso shows
  "ID ? unavailable / torso unconfirmed" at the shoulder midpoint. Mask panels
  still render the current observation's own mask and add an ID color swatch.
  Raw (no-tracking) diagnostic keeps frame-local slot colors.
- `scripts/operator_ui.py` `operator_status`: new idle-state wording — identity
  ambiguous / N participants tracked (no pair designated) / PAIR TRACKED - IDs a/b
  evaluating; no hug yet / PARTNER TEMPORARILY LOST / participant seen, torso not
  confirmed / ONE PARTICIPANT TRACKED - partner not detected. CANDIDATE,
  CONFIRMED and RELEASING wording and the interaction machine are unchanged.

### Checks

| Check | Result | Evidence |
|---|---|---|
| `& .\.venv\Scripts\python.exe -m unittest discover -s tests -v` | PASSED | 224 tests OK (test_perception.py 22 → 27; test_operator_ui.py +2 and one expectation updated from SEARCHING to PAIR TRACKED). New checks: stable color/ID across slot reordering, weak hip presence, two→one→two with current-frame masks only, bystander ambiguity without swap or new IDs, gray uncertain skeletons with torso reason, partner-visibility statuses, and two people apart/together staying IDLE with zero qualifying time and inactive cover. |
| `py_compile` of both changed scripts; `git diff --check` | PASSED | Exit 0 for both. |
| After-change replay, detection/pair counts | PASSED | Identical to baseline in all windows (drawing/status changes do not alter detection or tracking). |
| After-change replay, operator status | PASSED | [8,16): PAIR TRACKED 60/80, PARTNER TEMPORARILY LOST 4, ONE PARTICIPANT TRACKED 10, uncertain 6. [16,23): ONE PARTICIPANT TRACKED 49, uncertain (zero poses) 19, partner lost 2. [40,50): PAIR TRACKED 19, PARTNER TEMPORARILY LOST 24, ONE PARTICIPANT TRACKED 49, uncertain 7, torso not confirmed 1. No hug timing started at any point. |
| Debug rendering on replay frames 8.0 and 40.4 s | PASSED | Visual check: ID 1 keeps its color; the rejected torso is gray with a readable two-line reason. |
| Partner availability during contact | FAILED | [16,23) and [42.2,48.8) still have no eligible pair; the detector returns one pose. Exposed as ONE PARTICIPANT TRACKED, not fixed. |
| Live operator/webcam trial with participants | COULD-NOT-RUN | No consented participants or operator session were available in this session. |

**Readiness for the hug-recognition follow-up:** not yet. When participants stand
apart or side by side and are fully framed, pairs are tracked and visible, but
during contact on this footage the second person is not detected, so hug evidence
cannot be evaluated there. The next step is a live webcam trial with full-body
framing (hips inside the frame) at the real camera resolution to measure whether
two poses survive contact without the screen-crop degradation.

### Follow-up: masked second detection pass

`SecondPassLandmarker` in `scripts/pose_diagnostic.py` (returned by
`_make_landmarker`, so both the diagnostic and `PerceptionWorker` paths use it):
when VIDEO-mode detection returns exactly one pose with a mask, it fills that
person's dilated mask with gray and runs a separate IMAGE-mode Lite instance on
the copy. One extra pose is added only when its torso lies outside the blanked
region and more than half a mean torso length from the first torso. Tracker,
evidence, interaction and cover code are unchanged.

Same screen-crop replay, plain Lite vs second pass:

| Window | Pairs (plain → second pass) | Consecutive pair samples | Longest gap without a pair |
|---|---|---|---|
| [8,16) apart → approach | 62/80 → 68/80 | 56 → 60 | 1.0 → 0.2 s |
| [16,23) first hug | 0/70 → 15/70 | 0 → 10 | 7.0 → 4.7 s |
| [40,42.2) side by side | 10/22 → 12/22 | 4 → 6 | 0.3 → 0.3 s |
| [42.2,49) second hug | 1/68 → 30/68 | 0 → 20 | 6.7 → 1.2 s |

- Near-duplicate torsos unchanged (5 and 0). Gained pairs checked by eye at
  16.1, 44.8 and 47.3 s: the second skeleton is on the second person. Results
  are deterministic across repeated runs.
- Per-frame detection time, quiet laptop, two interleaved runs: plain p50 ≈ 21–25 /
  p95 ≈ 30–37 ms; second pass p50 ≈ 31–42 / p95 ≈ 44–46 ms. Under heavy background
  load the same comparison measured p95 ≈ 72 vs 114–120 ms, so live timing must be
  confirmed on the operator laptop.
- Every-other-frame variant rejected: pairs in the two hugs dropped to 7 and 15,
  and consecutive pair samples fell to 0. Hug timing only accumulates between
  consecutive qualifying frames, so those pairs could not time a hug.
- Not fixed: the deepest contact (18.3–23 s) still yields one pose, and an ID
  transfer remains in the second approach. ID 1 moves to the white-shirt
  participant at ≈43.4 s, when detection returns one merged pose, and returns at ≈48.3 s.

| Check | Result | Evidence |
|---|---|---|
| Unit suite | PASSED | 228 tests OK; 4 new `SecondPassTest` cases (partner added with own mask and only the first person blanked; duplicates inside the mask or near the first torso rejected; skipped unless exactly one pose with a mask; both models released on close). |
| Production `_make_landmarker` replay | PASSED | Pairs [8,16) 68, [16,23) 15, [40,50) 50, matching the experiment. |
| `PoseEngine` smoke on a replay frame | PASSED | Engine with the wrapper returned an observation and mask without error. |
| ID continuity through contact | FAILED | ID transfer at ≈43.4–48.3 s persists. |
| Live webcam/operator trial | COULD-NOT-RUN | No consented participants or operator session available. |

## Live hug and blend hold revision — November 24, 2026

After user approval, the live pipeline was changed to confirm after 0.8 seconds of qualifying evidence, use contact 0.01 and raised-wrist 1.0, and temporarily use a single nearby current outline after a confirmed pair blends. The hold is capped at eight continuous seconds, and other identity loss still follows release; a merged outline remains identity-untrusted and partial. Reconstruction accepts this explicitly marked partial cover. These are provisional heuristics, not verified participant identity or complete segmentation.

The existing private OBS recording was replayed locally, every sixth frame, using the same original-camera crop and High preset described above. The interaction pipeline confirmed at 17.0 s and 43.3 s. Current cover was available for 44/75 sampled frames in the first labeled hug (15.6–23.0 s), and 50/63 in the second (42.5–48.7 s). Cover appeared in 14/20 samples in the uncertain after-hug interval (23.3–25.2 s) and 10/33 samples while separating (48.8–52.0 s). It appeared in 0/99 apart and 0/59 side-by-side samples. These counts include partial masks; they do not prove both people were fully hidden. Cover flickers. No independent new negative interactions were available.

An offline side-by-side video was rendered locally with current detection and cover plus Big-LaMa per eligible frame. It is not a recording of the live asynchronous cache or a live performance measurement. It reconstructed 118 sampled frames. The existing private footage and resulting video stayed local.

| Check | Result | Evidence |
|---|---|---|
| Full automated suite | PASSED | 241 tests in 54.703 s; an additional reconstruction-controller blend test added afterward passed separately. |
| Existing recording replay | PASSED | Both labeled hugs confirmed; apart and side-by-side windows had no cover. |
| Continuous, complete disappearance | FAILED | Coverage flickered, current single-person masks may omit body parts, and cover persisted into after-hug/separating intervals. |
| Live application with participants | COULD-NOT-RUN | No participants or webcam session were available. November 25 trial steps are in `docs/PHASETASK.md`. |

This is a single clip and does not establish detection accuracy for half hugs, selfies, handshakes or passersby. During a single-outline hold one person can leave undetected while the other remains covered; identity is not established. Actual reconstruction quality, real-time behavior, full-body coverage and stopping after separation require the planned live trial.

### Subsequent cover stabilization — November 24, 2026

The live effect now wraps the base cover in a padded bounding envelope and holds the last envelope for up to 0.6 seconds on empty detections. It reports estimated/partial coverage; other observations clear the history so the normal bystander-protected cover applies. The reconstruction controller accepts this bounded estimate. It intentionally includes background, is not a tracked silhouette and cannot ensure that moving or undetected body parts are covered.

The same High-preset, every-sixth-frame replay produced cover on 61/75 first-hug samples and 55/63 second-hug samples, compared with 44/75 and 50/63 before stabilization. It covered 19/20 samples in the uncertain after-hug interval and 10/33 during separation; apart and side-by-side remained 0/99 and 0/59. These numbers measure an effect area, not complete concealment. At one visually inspected sample, 21.0 s, both visible people were hidden by the generated area; that does not establish complete coverage for all frames. The extracted inspection image was deleted.

| Check | Result | Evidence |
|---|---|---|
| Automated tests | PASSED | Full suite: 245 tests in 60.575 seconds; after the final ambiguous-observation history-clear fix, 76 affected tests and the expanded history-clear test passed. |
| Local replay | PASSED | Both hugs confirmed; cover availability improved in these sampled windows. Offline Big-LaMa replay reconstructed 147 frames. |
| Continuous, complete concealment | FAILED | The effect was not present on every sampled hug frame; masks and padded bounds can still miss body parts. |
| Stop immediately after separation | FAILED | The effect remained present in some labeled after-hug/separating frames. |
| Live participant demo | COULD-NOT-RUN | No participant webcam session was conducted. |

### Follow-up: clothing-color identity and a multi-person detector comparison

**Clothing-color identity (adopted).** `adapt_result(metadata, result, image)` now
stores a hue/saturation histogram of each usable torso's mask pixels
(`Observation.appearance`); `PoseEngine` and the synchronous diagnostic pass the
source frame. `ParticipantTracker` uses it three ways, and behaves exactly as
before when no fingerprint is available:

1. A position match whose colors differ beyond `appearance_gate` (0.55) is refused.
2. A brand-new track whose colors clearly match an *expired* ID (distance ≤ 0.5,
   at least 0.15 better than any other known ID, last seen ≤ 6 s ago) gets that ID back.
3. When two close people collapse into one skeleton, it keeps its ID only if its colors
   are clearly closer to its own fingerprint; otherwise it is marked ambiguous.

Fingerprints are learned only on clean frames (two or more tracked people more than
1.2 mean torso lengths apart, no ambiguity) and are cleared on reset and scene change.
Thresholds come from this one recording (same person 0.16–0.41, different people
0.58–0.73) and are provisional.

Same replay (second pass on), old tracker vs. color tracker. Side switches count an ID moving
between the left (white shirt) and right (shirtless) positions; frames checked by eye.

| Window | Side switches | Samples on wrong person | Pairs (back-to-back) | New IDs |
|---|---|---|---|---|
| [8,23) first approach | 4 → 3 | 4 → 2 | 83 (70) → 85 (73) | 4 → 5 |
| [40,50) second approach | 4 → **0** | 38 → **0** | 50 (32) → 59 (39) | 5 → 3 |

- Second approach: ID 2 stays on the white-shirt participant and ID 1 on the
  shirtless participant through the hug (checked by eye at 45.3 s and 49.5 s);
  merged poses at 43.4 and 46.6 s are left ambiguous instead of taking an ID.
- First approach, 21.2–22.9 s: the detector's single skeleton is half of each
  person (head on one, body on the other). It now receives its own new ID instead
  of a participant's; its remaining "switches" are that blended skeleton drifting
  across the middle of the frame, not an identity transfer.
- Tracker time p95 ≈ 0.3 ms per frame; the histogram itself is a small masked region.
- Not covered: similar clothing (designed to fall back to ambiguous; unit-tested
  only), changing light, and live camera colors.

**Keypoint R-CNN (torchvision, BSD licence; not adopted).** Weights
`keypointrcnn_resnet50_fpn_coco-fc266e95.pth` (226 MB) were downloaded to the user's
torch cache, outside the repository. Same frames, RTX 4050, persons with score > 0.8
and confident torso keypoints:

| Window | MediaPipe Lite + second pass | Keypoint R-CNN |
|---|---|---|
| [8,16) apart | 71/80 two poses | **80/80** |
| [16,23) first hug | 16/70 | **30/70** |
| [40,42.2) side by side | 22/22 | 22/22 |
| [42.2,49) second hug | **40/68** | 23/68 |
| Inference p50 / p95 | ≈30–45 / 44–60 ms (CPU) | ≈97 / 112 ms (GPU) |

R-CNN was better apart and in the first hug, worse in the second hug, about
2–3× slower, and provides no segmentation masks for the cover. It was not adopted.

| Check | Result | Evidence |
|---|---|---|
| Unit suite | PASSED | 234 tests OK; 6 new `AppearanceTrackerTest` cases (fingerprint requires image, mask and torso; wrong clothes never take an ID; returning person regains the ID while a stranger gets a new one; two-tone merged skeleton is ambiguous while clear colors keep the ID; identical clothes fall back to ambiguous; reset and scene change forget fingerprints). |
| Production replay of the color tracker | PASSED | Second approach 0 side switches / 0 wrong-person samples. |
| Deepest contact (≈18.3–23 s) | FAILED | Still one blended skeleton; no detector tested separates it reliably. |
| Live webcam/operator trial | COULD-NOT-RUN | No consented participants or operator session available. |

### Follow-up: hug rule that matches what a hug looks like on camera

**Why the old rule never confirmed.** On the full 57 s replay (High preset, production
detector and tracker) no frame passed. During both hugs the arm distance was 0.6–0.9
against a 0.60 limit, because arms wrapped behind a partner's back sit far from the
partner's torso center. Movement needed 0.5 s of unbroken same-pair history, which
hugs almost never provide, so it stayed unavailable. A single missing identity or failed
frame reset the candidate.

**What separates hugs from look-alikes.** Eye-labeled intervals (apart 5.4–15.2 s,
side by side 36.4–42.2 s, separating 48.8–52 s; hugs 15.6–23 s and 42.5–48.7 s) gave
these medians: proximity 1.1–1.5 (hugs) vs 1.3–1.7 (others) and arm distance 0.7–0.8 vs 0.9–1.1, both
overlapping. Body-outline contact was 0.05–0.06 in hugs and 0.00 for all non-hug intervals.
Hanging wrists sat about 1.1 torso lengths below the shoulders when standing side by side,
versus about 0.4–0.6 during hugs.

**Changes** (`scripts/hug_evidence.py`, `scripts/interaction.py`, `scripts/perception.py`):

1. New required **contact** cue: outlines must touch (≥ 0.02 of the smaller outline).
2. The **arm** cue also passes when a wrist is raised (≤ 0.8 torso lengths below its shoulders).
3. **Movement** may veto (moving apart) but unavailable movement no longer blocks.
4. **Timing:** each observed passing frame adds its own frame interval; missing frames add
   nothing. Missing identity, unavailable cues and momentary arm/contact misses pause the
   candidate for up to 1.0 s instead of resetting it. Only separation (failed proximity) resets.
5. Defaults: confirmation 1.5 → 1.2 s, pause tolerance 0.2 → 1.0 s, release 0.5 → 1.5 s.
6. Tracker identity during contact: the color check is now relative (refuse only when colors
   clearly match *another* known person). Re-identification may also reclaim an ID that is
   alive but unmatched this frame, because the partner's skeleton jumps between detector
   passes while bodies press together.

**Grid check before choosing values** (simulation over contact 0.01–0.03, raised wrist 0.7–0.8,
pause 0.6–1.0 s, confirmation 1.0–1.5 s): none of the 24 settings confirmed a hug in any
non-hug interval. The chosen middle setting caught both hugs.

**Production replay, whole recording, High preset (the recording's preset):**

| Event | Result |
|---|---|
| Hug 1 (≈15.6–23 s) | Confirmed at **18.1 s** |
| Hug 2 (≈42.5–48.7 s) | Confirmed at **47.2 s**; released at 49.8 s after separating |
| Non-hug candidates (apart, side by side, after hug, separating) | Peak observed time 0.0–0.4 s; **0 false confirmations** |
| Identity side switches | 0 in both approaches (first approach was 3 before this change) |
| Standard preset | Hug 2 confirmed (47.2 s); hug 1 not (its proximity sits between the presets) |

Limitations:
- Hug 1 is released at 19.8 s while still hugging: the bodies blend into one skeleton for ≈5 s,
  longer than the 1.5 s release delay. During blends the identity is untrusted, so the cover is suppressed.
- One recording, two hugs, a few negative types. Handshakes, side hugs with an arm over the shoulder,
  selfies with touching shoulders, and people walking past each other were not recorded. A raised
  hand plus touching bodies could plausibly produce false positives there.
- The confirmation time and contact thresholds are tuned on this clip and need validation on new recordings.

| Check | Result | Evidence |
|---|---|---|
| Unit suite | PASSED | 238 tests OK. New or changed: contact pass/fail/unavailable; raised-arm pass vs hanging-arm fail; per-frame credit; momentary miss pauses while separation resets; missing identity pauses then resets after the tolerance; a 1.0 s blend is held but 1.1 s is not; real-pipeline confirmation at 1.3 s with no warm-up. Mechanism tests pin the original timings explicitly. Fixtures now give synthetic people touching outlines. |
| Whole-recording replay (High) | PASSED | Both hugs confirmed, 0 false confirmations. |
| Hold through the deepest blend | FAILED | Hug 1 released at 19.8 s during a ≈5 s blend. |
| Live webcam/operator trial | COULD-NOT-RUN | No consented participants or operator session available. |


## November 26, 2026: inspector and recovery investigation

The checkout started clean at 761ebb2. A local replay sampled every sixth frame from 53.0 to 69.9 s, using the 640 x 480 INTER_LINEAR resize of ORIGINAL frame[179:580, 74:608], BGR appearance input, source timestamps, Lite and Standard. On [60,69), output was one pose on 78 samples, two on 11 and zero on one; there were 10 eligible pair samples, zero passing pairs and seven proximity failures. Several detected torso centers fell on a face, neck or arm. Confirmations in this interval were zero. The original recorded run showed partial coverage at 18 s, lost/uncertain cover around 39–52 s, and two people tracked apart at 55–58 s. A candidate at 7 s and partial cover at 8 s while the participants appeared apart warrant a full false-trigger investigation. These are sampled observations, not a measured longest-loss duration.

An experimental extra image-mode pass cropped around the last matched missing-partner location on the same original frames. It produced geometrically eligible candidate centers in 38 of 78 one-pose attempts, and no candidate or a duplicate in 40. Its extra pass took approximately 30.3 ms p50 and 52.7 ms p95 on this offline run. Some centers were near a neck; it was not integrated because reliable mask alignment, identity, duplicate and bystander validation and effect on confirmations were not established. No change to tracking, hug thresholds or retention was made.

Snapshot inspection is now opt-in with i, updates a single open window and avoids rendering hidden snapshots; Qt requests non-activating display. Automated coverage includes normal hidden, open, multiple-completion, dismissed and explicitly reopened paths, plus Qt bridge dismissal. OpenCV focus behavior and the complete inspector lifecycle require a real desktop check.

| Check | Result | Evidence |
| --- | --- | --- |
| Automated suite | PASSED | `python -m unittest discover -s tests -v` completed successfully; focused inspector and Qt bridge tests also passed. |
| Bounded November 26 replay baseline | PASSED | 90 samples, 10 eligible pair samples, no passing pairs; tracking code unchanged. |
| Sustained-hug acquisition and retention | FAILED | No passing pair in [60,69); confirmed cover lost in the recorded first hug. No tracking fix was adopted. |
| Early ordinary-action negative | FAILED | Recorded candidate and partial cover while participants appeared apart around 7–8 s; full onset/offset trace remains open. |
| Hidden snapshot path | PASSED | Mocked normal operator path creates no snapshot and does not render one. |
| Native OpenCV / Qt focus and full inspector lifecycle | COULD-NOT-RUN | No interactive camera/desktop trial. |
| Camera timing, 15 updates/s and latency targets | COULD-NOT-RUN | Camera 0 unavailable through both DirectShow and Media Foundation. Recorded UI: 9.3 distinct updates/s and last-120 application-read-to-submit p95 192.57 ms; neither is a fresh measurement. |
| November 24 regression replay | PASSED | Documented ORIGINAL crop, High preset, every sixth frame: confirmations at 17.0 and 43.3 s; first-hug cover 61/75 and second-hug cover 55/63, matching the earlier stabilization report. |
| Consented webcam | COULD-NOT-RUN | Camera 0 unavailable; no fresh live trial. |

Unmeasured: longest effect loss during actual contact, false-activation count, release after separation, automated popup count with multiple real completions, per-pass live cost, display cost, and cold/warm reconstruction. Preserve all related acceptance items open.


### Follow-up: apparent scale and per-pass measurement

On the unobstructed 5.0–7.0 s portion of the November 26 recording, using the ORIGINAL panel at the earlier window position, a candidate began at 6.0 s while the participants appeared apart. Their estimated torso lengths were approximately 264 and 110 pixels. A new provisional 2.2 apparent-scale limit for the raised-arm fallback prevents those samples from passing: passing samples change from several to zero, and the candidate no longer starts. This interval ends before the window moves; it is not a complete 6–10 s false-activation measurement. A real hug between people with a large apparent size difference may now be missed.

With the same scale guard in an offline November 24 replay (documented original crop and High sensitivity), confirmation remained at 17.0 and 43.3 s and cover counts remained 61/75 and 55/63. On November 26 [60,69), the original 10 eligible samples still produced zero passing pairs and no confirmation. The guard does not fix acquisition or sustained retention. A 1.8 scale ratio guard and a raised-wrist threshold of 0.35 were rejected because the November 24 second hug deteriorated substantially.

First- and second-pass inference times now appear separately in normal-run metrics as `perception_primary_ms` and `perception_second_ms`; the latter contains only frames where the second pass ran. On a local 53–70 s Lite replay of the November 26 crop, one run measured primary p50/p95 47.46/69.41 ms, second-pass 28.24/52.04 ms, and combined wrapper 74.81/103.89 ms. These are offline inference times, not camera-to-display latency. OpenCV thread-count comparisons did not show a meaningful speed gain. A 512-pixel inference trial reduced median wrapper time from about 72.5 to 71.4 ms but reduced eligible pairs from 10 to 2 in [60,69), so it was rejected. A location-guided crop produced some distinct-color candidates but also misplaced torso centers near heads; it was not integrated or counted as reliable acquisition.

| Follow-up check | Result | Evidence |
| --- | --- | --- |
| Full automated suite | PASSED | 256 tests in 123.665 s, using the requested unittest discovery command. |
| Early candidate, sampled unobstructed segment | PASSED | 5.0–7.0 s: new scale guard produced no passing pairs or candidate; the remainder of the event was not replayed. |
| November 24 hug regression | PASSED | Confirmations 17.0 and 43.3 s; cover 61/75 and 55/63, equal to the recorded baseline. |
| Sustained-hug acquisition and confirmed retention | FAILED | November 26 [60,69): 10 eligible pairs and zero passing pairs, unchanged; no new validated recovery method. |
| Preview-rate improvement | FAILED | No quality-preserving speed improvement established; 512-pixel input loses pair detections. |
| Fresh normal camera / live display | COULD-NOT-RUN | Camera 0 failed to open with both DirectShow and Media Foundation. |

Per-pass timings exclude camera buffering, transfer to the worker, postprocessing and display. The 15 updates/s and end-to-end targets remain unverified, as do broad false-positive rates, departures, bystander crossings and performance with large participant size differences.


### Follow-up: current-frame guided recovery and release

`PoseEngine` now tries an aspect-preserving crop around a recently matched missing participant in place of the masked second pass when two recent, distinct clothing fingerprints and the current primary pose support the search. A new pose and mask must come from the current original image. Acceptance also checks both heads, torso geometry, the candidate position, color distinctiveness and duplicate-mask overlap. The cached location is only a search hint; it does not itself create an observation or confirmation. Three observed people clear the hints; scene changes and pipeline invalidation clear the recovery tracker. These heuristics are not reliable biometric identity and similar clothing, crossing bystanders, occlusion, lighting changes and partial masks remain open concerns.

On the November 26 Standard replay beginning fresh at 53.0 s, the production pose engine and tracking pipeline confirmed IDs 1 and 2 at 60.3 s. On [60,69), eligible pairs rose from 10 to 79 and passing pairs from 0 to 76; an effect area was present on 87/90 samples, compared with none before. This does not prove complete concealment. After contact weakens, the locked interaction now ends after sustained weak contact following previously strong contact; the same weak evidence cannot immediately reconfirm. In this replay it ended at 70.7 s and remained off through 71.5 s, the last sampled time checked before the original panel was obscured. Before this release rule the effect persisted through 71.5 s. The separate unobstructed 5.0–7.0 s ordinary-action segment produced zero candidates, confirmations and effect samples. Replaying from 8.0 s initially exposed an incorrect confirmation at 10.4 s before contact; the final rule requires stronger outline contact for raised-arm-only evidence and moved first-hug confirmation to 13.7 s, after visible contact. From 12.0–24.0 s effect appeared on 103/120 samples; the first 17 samples occurred before confirmation.

On the November 24 High-preset replay, confirmations occurred at 17.1 and 44.0 s, with effect on 54/75 and 48/63 samples in the two prior hug windows. The previous numbers were 61/75 and 55/63, so both hug windows regressed by seven samples. Both remain partial-effect measurements, not complete concealment.

An alternating, identical-input comparison measured full `PoseEngine` p50/p95 64.42/91.27 ms with the previous masked path and 80.07/104.36 ms with guided recovery. This is offline inference plus adaptation and shadow tracking, not a live processed rate or sensor-to-display latency; the guided path is slower in this trial. It did not demonstrate the 15 updates/s target. Cold/warm reconstruction, bystander-crossing footage, one-person departure, OpenCV focus and a consented webcam run remain unverified. Camera 0 could not be opened from the agent environment.

| Check | Result | Evidence |
| --- | --- | --- |
| Full automated suite | PASSED | 265 tests in 111.418 s with the requested unittest discovery command. |
| November 26 second-hug replay | PASSED | Same IDs 1/2 confirmed at 60.3 s; 79 eligible pairs and effect 87/90 in [60,69). |
| Sampled separation | PASSED | Effect stopped at 70.7 s and stayed off to 71.5 s, before the ORIGINAL panel was covered. |
| November 24 coverage regression | FAILED | First hug 54/75 vs previous 61/75; second 48/63 vs 55/63. |
| Speed | FAILED | Offline guided engine p50 80.07 ms vs masked baseline 64.42 ms; no fresh camera measurement. |
| Real bystander crossing, departure and live trial | COULD-NOT-RUN | No suitable live participant session or unobstructed labeled crossing was available. |


## November 26, 2026: review of 4b24b36, cover hold, inspector reuse and camera rate

The checkout started clean at 4b24b36 (pushed to origin/main), not 761ebb2. All replays use the production `PoseEngine` → `ParticipantTracker` → `HugEvidenceCalculator` → `InteractionMachine` → `CoverStabilizer` on every sixth frame at source timestamps, Lite model, BGR input. November 26 uses ORIGINAL `frame[179:580, 74:608]` resized to 640 x 480 (INTER_LINEAR), Standard; frames whose ORIGINAL header strip differs from the 45 s reference (snapshot popups) are skipped, which removes most of 25–38.4 s. November 24 uses `frame[279:639, 141:621]`, High. The 761ebb2 baseline was replayed from an exported copy of that commit's `scripts/` on identical frames. Sample counts differ by one from earlier reports because of window boundaries.

Findings on 4b24b36: guided recovery fixed the November 26 second hug and the 0:06–0:11 false trigger (761ebb2 falsely confirmed at 9.6 s while the participants stood apart, one with a hand behind the head). The November 24 coverage loss had two causes. (1) At 19.9 s the tracker gave the merged outline a new ID because the two stored clothing fingerprints were within the 0.15 re-identification margin (0.295 vs 0.343; 761ebb2: 0.294 vs 0.511); the interaction machine still held it as the pair's blended outline, but the cover stabilizer treated the new ID as a possible bystander and dropped the hold before the empty-detection frames. (2) Hug 2 confirmed 0.7 s later because raised-arm-only samples with weak outline contact (0.14–0.18) are now unavailable; apart raised-arm samples on November 26 reached 0.10, so the 0.2 cutoff was kept rather than leave a 0.03 margin from one example.

Changes: `CoverStabilizer` no longer treats the single outline the interaction machine has marked as blended as a bystander (a second observation still disables the hold). An open OpenCV reconstruction inspector is no longer destroyed when a result ends; it keeps its last image and is not recreated on the next interaction. Camera opening tries Media Foundation before DirectShow. Rejected: removing primary-person pixels from guided masks (November 26 [60,69) eligible pairs fell 79 → 44) and skipping fingerprint learning on guided frames (no change). DirectShow MJPG/30 fps requests were ignored (still YUY2, 10 fps).

| Replay metric | 761ebb2 | 4b24b36 | This change |
| --- | --- | --- | --- |
| Nov 26 [60,69) eligible / passing pairs | 10 / 0 | 79 / 76 | 79 / 76 |
| Nov 26 second hug confirmation, effect | none, 0/90 | 60.3 s, 87/90 | 60.3 s, 87/90 |
| Nov 26 release after separation | n/a | effect ends 70.6 s | effect ends 70.6 s, off through 71.5 s |
| Nov 26 apart 5–11 s: confirmations, effect | 1 (9.6 s), 14/38 | 0, 0/38 | 0, 0/38 |
| Nov 26 first hug 13–25 s: effect, longest gap after confirmation | 84/117, 3.2 s | 102/117, 0.7 s | 102/117, 0.7 s |
| Nov 26 first held hug: confirmation, gap after confirmation | 45.8 s | 45.3 s, 0 | 45.3 s, 0 |
| Nov 24 confirmations | 17.0, 43.3 s | 17.1, 44.0 s | 17.1, 44.0 s |
| Nov 24 hug 1 effect (15.6–23.0) | 60/74 | 54/74 | 58/74 |
| Nov 24 hug 2 effect (42.5–48.7) | 54/62 | 47/62 | 47/62 |
| Nov 24 apart 0–15.6 s effect | 0/156 | 0/156 | 0/156 |

Live timing used the normal `pose_diagnostic.main(["--reconstruct", "--model", "lite", "--metrics-output", <new dir>])` entry point for 45 s with an empty scene; only `cv2.waitKey` was wrapped to press q at the deadline. The timing boundary is application read (after `capture.read()` returns) to native display submission; it excludes sensor and driver latency.

| Live metric (no participants) | DirectShow (before) | Media Foundation (after) |
| --- | --- | --- |
| Camera reads/s | 9.99 | 23.2 |
| Distinct processed updates/s | 9.99 | 23.1 |
| Camera read p50/p95 | 76 / 92 ms | 12 / 57 ms |
| Primary pass p50/p95 | 11 / 13 ms | 11 / 12 ms |
| Second pass | did not run | did not run |
| Tracking + rules + cover | ≈ 2 ms | ≈ 2 ms |
| Composition / render | 11 / 6 ms | 11 / 6 ms |
| App read-to-submit p50/p95 | 118 / 135 ms | 67 / 110 ms |

With people present, offline engine time in the hug replays was 50–110 ms p50, so the two-person rate will be lower than 23.1/s; it was not measured live.

| Check | Result | Evidence |
| --- | --- | --- |
| Full automated suite | PASSED | `python -m unittest discover -s tests -v`: 268 tests OK. |
| Focused regressions | PASSED | Blended outline with new ID keeps hold, extra person cancels it; inspector reused across ended results (one window, one render per result); Media Foundation tried before DirectShow; existing partner-recovery duplicate/bystander/expiry, weak-contact release and Qt bridge dismissal tests pass. |
| November 26 second-hug retention and release | PASSED | Table above. |
| November 26 early raised-hand negative | PASSED | No confirmation or effect in 5–11 s. |
| November 26 first held hug acquisition | FAILED | 39.2–44.3 s identity churn (both people ambiguous, new IDs) before confirmation at 45.3 s; replay gap from popups contributes. |
| November 24 regression | FAILED | Hug 1 58/74 vs 60/74; hug 2 47/62 vs 54/62 (0.7 s later confirmation). |
| Camera rate | PASSED | 9.99 → 23.1 distinct updates/s, empty scene. |
| 15 updates/s with two people, confirmation-to-cover, cold/warm reconstruction | COULD-NOT-RUN | No consented participants in front of the camera. |
| Automatic popups | PASSED (automated) | Normal path creates zero snapshot windows; live run had no interaction. |
| OpenCV/Qt focus with real completions, bystander crossing, departure | COULD-NOT-RUN | No live participant session. |
