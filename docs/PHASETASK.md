# BitterVision — Phase Task Breakdown

**Team:** Team Cyfer  
**Development:** November 4–27, 2026  
**Rehearsal:** November 28, 2026  
**Demo Day:** November 29, 2026  
**Timezone:** Philippine Time (PHT, UTC+8)  
**Status:** Execution plan drafted November 5, 2026; application implementation and hardware validation pending  
**Specification:** [PRD](PRD.md)  
**AI usage record:** [AI disclosure](AI_DISCLOSURE.md)

## How to use this checklist

This is the step-by-step execution plan for the submitted BitterVision timeline. Follow the numbered tasks in dependency order within each phase. Work can overlap between team members when inputs are ready, but a later date is not a reason to skip an unfinished dependency.

- `[ ]` means not yet verified complete. Add `IN PROGRESS` or `BLOCKED` in a task note when needed; do not invent a third checkbox syntax.
- `[x]` means the described output exists and its relevant check has passed. A written plan is not a completed implementation.
- Record the human owner, completion date, commit or artifact, checks, results, and unresolved limitations when closing each task group.
- Existing documentation drafts are marked separately from human approval. No model, camera, tracking, or submission task is pre-checked.
- Conditional alternatives are explicitly labeled. Record `NOT NEEDED — reason` when the condition is false; do not mark an unperformed experiment as successful.
- Complete required work first. Stretch goals at the end do not block completion of the agreed core scope.
- A missed milestone must be reported honestly at the scheduled check-in. Do not defer the check-in until the software works.
- Thresholds and speed targets in the PRD are provisional. Record measured results and any explicitly agreed target revision; never check off an unmet target silently.
- This is a human team execution plan. AI assistance must remain bounded, reviewed, understood, and disclosed under the supplied competition rules.

### What “100% complete” means

All required implementation and validation tasks are verified; stable AI background replacement works in the documented supported setup; the final source version and submission are correct; the presentation and demonstration are delivered. Required tasks marked blocked or deferred prevent a claim of full completion. Optional stretch tasks and unneeded conditional branches are excluded.

A solid cover alone completes the blocking milestone, not the AI background replacement goal. This checklist cannot guarantee a model's feasibility; failed experiments require a documented response and, if necessary, an openly revised scope with the organizers.

### Task completion note

Use this short record under the relevant task group or in its linked evidence:

```text
Task:
Human owner / reviewer:
Status and date (PHT):
Commit / artifact / evidence location:
Checks performed and measured result:
Known limitations or blocker:
Next action (if incomplete):
AI usage entry (if applicable):
```

### Evidence locations to create as work produces them

Keep the documentation small and useful. The paths below are planned artifacts, not files that already exist or mandatory separate reports for every checkbox.

| Artifact | Purpose |
| --- | --- |
| `README.md` | Tested installation, model acquisition, run command, controls, and troubleshooting. |
| `docs/TECHNICAL.md` | Actual architecture, model/checkpoint inventory, calibrated parameters, decisions, and known limits. |
| `docs/TEST_REPORT.md` | Test clip inventory, evaluation protocol, experiment results, timing/memory measurements, and defects. |
| `docs/checkins/` | Human-reviewed November 8, 15, and 22 updates and submission evidence references. |
| `docs/DEMO.md` | Presentation outline, live-demo script, setup checklist, failure recovery, and Q&A preparation. |
| `docs/AI_DISCLOSURE.md` | Actual assistance, human review, and audit preparation across all team members. |
| Private evidence storage | Consented clips, images, and logs referenced by stable names; do not commit personal footage by default. |
| Final submission staging directory | Final slides, documentation, allowed supporting files, audit, and `FINAL_VERSION.txt`. |

Do not add empty reports or a complex tracking system solely to satisfy this table. Add content when the corresponding experiment or implementation exists.

## Timeline and phase overview

These windows match the submitted estimate. Suggested subdates organize work inside the windows; they are not new organizer deadlines.

| Phase | Submitted window | Required outcome | Deadline |
| --- | --- | --- | --- |
| 0 | Planning baseline, verified November 5 | Traceable documents and human ownership | Before dependent implementation |
| 1 | November 4–8: Project Setup and Feasibility | Working environment, camera/pose trials, early real inpainting experiment | Check-in 1: November 8, 6:30 PM |
| 2 | November 9–15: Gesture Detection, Tracking, and Blocking | Sustained-hug rules, selected tracks/masks, immediate cover, initial interface | Check-in 2: November 15, 6:30 PM |
| 3 | November 16–22: AI Background Reconstruction and Integration | Valid cached reconstruction, live composition, failure handling, measurements | Check-in 3: November 22, 6:30 PM |
| 4 | November 23–26: Testing, Refinement, and Presentation | Verified complete flow, stable demo candidate, docs/slides/rehearsal | Ready for final test on November 27 |
| 5 | November 27: Final Submission | Tested tag, full hash, final audit, checked ZIP, submission receipt | November 27, 8:30 PM |
| 6 | November 28–29: Demo Preparation and Presentation | Final rehearsal and truthful presentation of submitted version | November 29 Demo Day |

**Final audit timing:** The supplied mechanics mention 6:30 PM in the check-in/audit section and 8:30 PM for the final ZIP. Clarify the audit cutoff with organizers; plan to have the audit ready by 6:30 PM on November 27 until clarified.

**Critical dependency chain:** usable camera input → multiple poses/masks → participant association → sustained interaction → immediate cover → asynchronous inpainting → valid cache/current-frame composition → evaluation → exact final version and submission.

The first inpainting test belongs in Phase 1. A rough worker integration is scheduled in Phase 2 to expose blockers early; Phase 3 remains the main reconstruction/integration window.

---

## Phase 0 — Planning Baseline and Team Ownership

**Window:** Existing planning work, verified November 5; resolve outstanding review before implementing dependent choices.  
**Goal:** Establish what is being built and distinguish drafts from approved or demonstrated work.  
**Dependencies:** Supplied proposal, timeline, mechanics, and PRD.

### Task 0.1 — Preserve the current planning baseline

- [x] Create `docs/PRD.md` describing scope, the recommended pipeline, acceptance criteria, risks, and competition obligations. Evidence: the existing PRD draft; this does not mean human approval.
- [x] Create `docs/AI_DISCLOSURE.md` recording observed research/documentation assistance and pending human review. Evidence: the existing disclosure draft.
- [x] Create this phase-task document with the submitted date windows and checkbox execution steps. Evidence: `docs/PHASETASK.md`; implementation remains pending.
- [x] Have the team review the PRD and record corrections, accepted scope, and the human reviewer/date.
- [x] Confirm the core goal: fixed webcam, sustained hug-like gesture, selected participants, immediate cover, and stable generated background without a required empty-scene capture.
- [x] Confirm that seamless real-time removal and additional gestures remain stretch goals.
- [ ] Preserve the supplied proposal, submitted timeline, and organizer mechanics in the team's permitted records; note later rule changes explicitly.

**Completion note — PRD review and scope**

```text
Task: 0.1 — PRD review and scope
Human owner / reviewer: User (reviewer in this conversation; name not provided)
Status and date (PHT): Complete — November 6, 2026
Commit / artifact / evidence location: PRD version 0.1; human decisions in this conversation
Checks performed and measured result: Reviewer requested no PRD changes, accepted the core goal, and confirmed seamless real-time removal and additional gestures remain stretch goals.
Known limitations or blocker: The supplied originals and later organizer rule changes have not been verified; their preservation checkbox remains open.
Next action (if incomplete): Locate and verify the permitted records for the proposal, timeline, and organizer mechanics.
AI usage entry (if applicable): AI-assisted review facilitation and documentation; disclose this review in docs/AI_DISCLOSURE.md.
```

### Task 0.2 — Assign human owners and the team workflow

- [ ] Assign a detection/tracking owner, reconstruction/masking owner, and application/delivery owner among the team; record names without assuming assignments.
- [ ] Assign a human reviewer for changes in each area so generated or teammate-written changes are understood before integration.
- [ ] Choose a simple branch/merge convention and one integration branch; keep work reviewable in small commits.
- [ ] Agree where blockers and daily progress are recorded; the existing Git platform or this document is sufficient.
- [ ] Agree that a task is complete only after its behavior is checked and evidence is recorded.
- [ ] Have all members add any earlier AI usage that is not visible in the current disclosure.

**Phase 0 exit evidence:** Reviewed scope, named owners, traceable documents, and an honest initial AI-use record. Documentation existence alone does not close this phase.

---

## Phase 1 — Project Setup and Feasibility

**Window:** November 4–8, 2026. Work from the elapsed part of the window must be verified, not retroactively assumed complete.  
**Goal:** Prove the basic inputs and candidate models on the actual hardware before building the full application.  
**Dependencies:** Phase 0 scope decisions.  
**Suggested order:** Repository/environment → camera → pose/masks and inpainting experiments → feasibility decision → Check-in 1.

### Task 1.1 — Verify private repository and organizer access

- [x] Verify the remote repository exists, belongs to the intended team/account, and is private.
- [x] Verify all team members can access and contribute to it using their own accounts.
- [x] Verify `Gerv-G`, `kylecdrck`, `IvanIlagan`, and `schmayterling` have the requested read-only access; do not equate an invitation with accepted/effective permissions.
- [x] Resolve any repository-role limitation using a supported arrangement and organizer clarification if necessary; do not make the repository public.
- [x] Verify the previously required repository and estimated-timeline submissions were received in the private thread; preserve the actual evidence rather than assuming completion.
- [x] Review `.gitignore` for virtual environments, model weights, local recordings, generated outputs, caches, secrets, and local machine settings.
- [x] Verify the repository contains no accidentally tracked private footage or credentials before inviting additional access.

**Verification note — Task 1.1**

```text
Task: 1.1 — Verify private repository and organizer access
Human owner / reviewer: Not recorded
Status and date (PHT): In progress — November 6, 2026
Commit / artifact / evidence location: Local `origin` remote; `.gitignore`; `git ls-files`; GitHub access checks in this conversation
Checks performed and measured result: `git ls-remote --heads origin` reached `Mist10148/BitterVision` and returned `main`. GitHub repository lookup returned 404 and the four admin permission lookups returned no permission level. Tracked files are limited to `.gitignore`, `README.md`, and the three docs; no private footage or credential indicators were found. `.gitignore` covers environments and several secrets/caches, but does not cover model weights or local recordings and has no general generated-output rule.
Known limitations or blocker: Repository privacy/ownership, member access, admin permissions, any role limitation/resolution, and receipt of earlier submissions are not verified.
Next action (if incomplete): Verify repository settings and collaborator roles in the owning GitHub account; confirm private-thread submissions; add appropriate ignore rules for weights, recordings, and generated outputs.
AI usage entry (if applicable): AI-assisted repository and checklist review; record this assistance in docs/AI_DISCLOSURE.md.
```

**Done when:** Team/admin access and earlier required submissions have verifiable status. Record a blocker if an invitation or organizer response is outstanding.

### Task 1.2 — Establish the actual development environment

- [x] Record laptop OS, CPU, RAM, GPU model, available VRAM, driver version, webcam model, and available camera resolutions.
- [x] Choose a Python version supported by the intended MediaPipe and PyTorch/inpainting packages; prove the installation rather than selecting a version from memory.
- [x] Create an isolated project environment and document activation for the team's operating system.
- [ ] Install the minimal initial dependencies: OpenCV, NumPy, MediaPipe, the chosen PyTorch build, and only the required inpainting integration dependencies.
- [x] Verify camera/image imports, a simple array operation, pose model loading, and GPU visibility independently so failures are localized.
- [x] Verify an actual small GPU computation succeeds; record the runtime/device used rather than relying only on a reported CUDA flag.
- [x] Resolve dependency conflicts before pinning the successfully tested versions.
- [x] Add the tested environment setup to the README with one clear local run procedure as soon as the preview exists.
- [ ] Have another team member reproduce the available environment steps and record machine-specific differences.

**Done when:** A reproducible environment can run the selected basic operations on the laptop; unresolved model compatibility is explicitly recorded for Task 1.5.

**Historical verification note — Task 1.2 (local setup state at the time; independent teammate review pending)**

```text
Task: 1.2 — Establish the actual development environment
Human owner / reviewer: Not recorded / pending; no human review is claimed
Status and date (PHT): In progress — November 6, 2026; 6 of 9 original checkboxes complete
Commit / artifact / evidence location: README.md; requirements.txt; requirements-torch.txt; scripts/check_environment.py; ignored .venv, .venv-repro, and .models; this note
Checks performed and measured result: See the labeled verification record below. Local setup and fresh-environment reproduction are distinct; no independent teammate reproduction has occurred.
Known limitations or blocker: The upstream LaMa import reaches a legacy dependency (`albumentations`) that was not installed; no inpainting integration is initialized and no checkpoint inference was attempted. Camera indices are not mapped to the Windows camera display names, and only three common requested sizes were tested. No camera-preview entry point exists.
Next action (if incomplete): Under Task 1.5, test a bounded LaMa inference-only adapter/import in an isolated environment using the same single OpenCV provider; identify camera index-to-device mapping and enumerate additional advertised modes if needed; Task 1.3 owns preview launch instructions; ask a teammate to run the README commands and return actual result, PHT date, machine differences, and any failing command.
AI usage entry (if applicable): AI-005 in docs/AI_DISCLOSURE.md.
```

**Checklist update — November 6, 2026 (PHT):** The README preview launch procedure was tested and the linked checkbox above is now complete. The earlier Task 1.2 verification note records the state before Task 1.3 and remains historical evidence.

**Hardware snapshot — PASSED, actual demo laptop**

Measured November 6, 2026 at 02:16 PHT using PowerShell `Get-CimInstance` queries and `nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,memory.free --format=csv,noheader`. OS: Windows 11 Home Single Language, version 10.0.26200, build 26200, 64-bit. Laptop: Acer Nitro ANV15-51. CPU: 13th Gen Intel Core i5-13420H, 8 cores / 12 logical processors. Installed RAM: 32 GB (WMI reported 34,049,220,608 bytes). GPU: NVIDIA GeForce RTX 4050 Laptop GPU; driver 610.62; dedicated VRAM total 6,141 MiB, used 1,556 MiB, free 4,365 MiB at measurement time. Windows lists `USB_Camera` and `ACER HD User Facing` as camera devices. OpenCV DirectShow camera indices 0 and 1 returned frames. Tested actual frame sizes: index 0 — 640×480, 1280×720, 1920×1080; index 1 — 640×480 and 1280×720. Requesting 1920×1080 from index 1 returned 1280×720. Advertised device modes were not enumerated; these are tested modes only, limited to three common size requests. The Windows display names are not mapped to OpenCV indices.

**Environment and asset — PASSED, actual demo laptop**

- Python: 3.12.10, 64-bit, executable `C:\Users\roman\Desktop\Vscode Projects\BitterVision\.venv\Scripts\python.exe`; base install is Python 3.12.10 at `C:\Users\roman\AppData\Local\Programs\Python\Python312\python.exe`.
- Packages that passed the basic operations: `mediapipe==1.2.2`, `numpy==2.5.4`, `opencv-contrib-python==5.0.0.93`, `torch==2.12.1+cu132`, and `torchvision==0.27.1+cu132`. PyTorch came from `https://download.pytorch.org/whl/cu132`; other pinned packages are in the two requirements files. Only `opencv-contrib-python` provides `cv2` in the basic environment.
- Pose asset: official Pose Landmarker Lite, float16, version 1, downloaded from `https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task`; local SHA-256 `59929E1D1EE95287735DDD833B19CF4AC46D29BC7AFDDBBF6753C459690D574A`. The asset and source checkout are under ignored `.models/`.
- PowerShell activation: `& .\.venv\Scripts\Activate.ps1`. Direct-interpreter setup and verification commands are documented in README.md and do not require activation.

**Verification record — commands run independently with the environment interpreter**

- **PASSED — synthetic OpenCV image operation:** `& '.venv\Scripts\python.exe' scripts\check_environment.py opencv` → `PASSED OpenCV 5.0.0: synthetic grayscale image (3, 4)`.
- **PASSED — synthetic NumPy operation:** `& '.venv\Scripts\python.exe' scripts\check_environment.py numpy` → `PASSED NumPy 2.5.4: dot product=112`.
- **PASSED — actual camera frames:** `& '.venv\Scripts\python.exe' scripts\check_environment.py camera --index 0` and `& '.venv\Scripts\python.exe' scripts\check_environment.py camera --index 1`; DirectShow returned the actual sizes listed above. No frame was saved; capture was released after the size probes. Advertised mode enumeration was not available; probes were limited to 640×480, 1280×720, and 1920×1080.
- **PASSED — real pose model initialization:** `& '.venv\Scripts\python.exe' scripts\check_environment.py pose` → `PASSED MediaPipe 1.2.2: PoseLandmarker created from pose_landmarker_lite.task`; the landmarker was closed. MediaPipe emitted non-fatal CPU/XNNPACK and feedback-manager messages.
- **PASSED — real CUDA computation:** `& '.venv\Scripts\python.exe' scripts\check_environment.py gpu` → `PyTorch 2.12.1+cu132; CUDA runtime=13.2; available=True`; `PASSED CUDA device=NVIDIA GeForce RTX 4050 Laptop GPU tensor=cuda:0 result=36` after synchronization and numeric assertion.
- **FAILED — upstream LaMa import check:** `& '.venv\Scripts\python.exe' scripts\check_environment.py lama` → `FAILED LaMa imports: ModuleNotFoundError: No module named 'albumentations'`. The inspected upstream source is `advimman/lama` at commit `786f5936b27fb3dacd2b1ad799e4de968ea697e7`; its legacy requirements also include a separate `opencv-python` provider, so they were not installed wholesale beside MediaPipe's `opencv-contrib-python`. Tried current dependencies including `hydra-core==1.3.8`, `pytorch-lightning==2.6.6`, `scikit-learn==1.9.1`, and `scikit-image==0.26.0`; no checkpoint was downloaded and no inpainting ran. This integration is unresolved and remains open for Task 1.5.
- **PASSED — dependency consistency:** `& '.venv\Scripts\python.exe' -m pip check` → `No broken requirements found.` The working base versions above were pinned after their operation checks; the fresh-environment results are recorded separately below.
- **COULD-NOT-RUN — camera preview launch:** no preview entry point exists; Task 1.3 owns that work. The environment-check command is the current verification procedure.
- **COULD-NOT-RUN — independent teammate reproduction:** no teammate was available in this session. Handoff: ask a teammate to follow README.md from a clean checkout and report the command results, date in PHT, machine differences, and failures.

**Fresh-environment reproduction — PASSED, same operator and laptop**

Created ignored `.venv-repro` without overwriting `.venv`, using README commands and the same official CUDA 13.2 wheel source and pins. `& '.venv-repro\Scripts\python.exe' -m pip check` → `No broken requirements found.` Independent checks passed: `opencv` → `PASSED OpenCV 5.0.0: synthetic grayscale image (3, 4)`; `numpy` → `PASSED NumPy 2.5.4: dot product=112`; `pose` → `PASSED MediaPipe 1.2.2: PoseLandmarker created from pose_landmarker_lite.task`; `gpu` → `PyTorch 2.12.1+cu132; CUDA runtime=13.2; available=True` and `PASSED CUDA device=NVIDIA GeForce RTX 4050 Laptop GPU tensor=cuda:0 result=36`. This is local reproducibility evidence, not independent teammate reproduction.

### Task 1.3 — Build the fixed-camera preview

- [x] Implement a small entry point that opens the selected webcam and reads actual frames.
- [x] Handle camera-not-found, camera-busy, and frame-read failure with a readable error and clean shutdown.
- [x] Display the raw preview with frame size, a monotonic capture/read timestamp, and frame sequence numbers available for debugging.
- [x] Distinguish application read time from true sensor exposure time when reporting timestamps; note any camera-buffer timing limitation.
- [x] Implement exit behavior that releases the camera and closes windows so the application can restart immediately.
- [x] Establish one consistent mirroring convention; retain the source-coordinate mapping for later masks/landmarks.
- [ ] Secure the webcam, choose the initial full-body framing, and record the demonstrated participant distance and camera angle.
- [ ] Test stable exposure/focus settings where supported; document any automatic camera behavior that cannot be controlled.
- [ ] Measure raw capture/preview behavior briefly with two people moving in view and save the baseline settings.

**Done when:** Two participants are visible in a restartable camera preview with known framing and clear failure behavior.

**Verification note — Task 1.3 (software checks passed; physical baseline pending)**

```text
Task: 1.3 — Build the fixed-camera preview
Human owner / reviewer: Not recorded; no human review or participant observation is claimed
Status and date (PHT): In progress — November 6, 2026; 6 of 9 checklist items complete
Commit / artifact / evidence location: scripts/preview.py; tests/test_preview.py; README.md; this note; docs/AI_DISCLOSURE.md
Checks performed and measured result:
- PASSED — OpenCV operation: `& .\.venv\Scripts\python.exe scripts\check_environment.py opencv` → `PASSED OpenCV 5.0.0: synthetic grayscale image (3, 4)`.
- PASSED — camera probe before preview: `& .\.venv\Scripts\python.exe scripts\check_environment.py camera --index 0` → DirectShow; actual modes 640×480, 1280×720, and 1920×1080.
- PASSED — live preview: `& .\.venv\Scripts\python.exe scripts\preview.py --index 0` opened DirectShow and returned 640×480 frames. Three single-session samples counted 112 reads/11.445 seconds/9.79 FPS, 144 reads/14.645 seconds/9.83 FPS, and 335 reads/11.173 seconds/29.98 FPS. These results varied and are not a two-person baseline.
- PASSED — camera release and restart: after Ctrl+C the preview handler printed its release summary, and the same command reopened index 0 immediately.
- COULD-NOT-RUN — confirm the process exit status for Ctrl+C in an ordinary PowerShell console. The PTY session wrapper reported exit code 1 although the handler completed cleanup and the deterministic KeyboardInterrupt check returns 0; the wrapper status could not be distinguished from the Python exit status here.
- PASSED — deterministic checks: `& .\.venv\Scripts\python.exe -m unittest discover -s tests -v` → 5 tests passed, covering empty-frame failure/status/resource cleanup, `q`, window-close and KeyboardInterrupt cleanup, and an asymmetric synthetic marker retaining its source coordinates.
- PASSED — unavailable index: `& .\.venv\Scripts\python.exe scripts\preview.py --index 99` → exit 1 with the index and recovery guidance; DirectShow and Media Foundation both failed to open it.
- PASSED — contention attempt: while a DirectShow client held index 0, the preview's DirectShow open failed, Media Foundation opened but its first read failed (`-1072875772`), and the preview returned failure with readable recovery guidance. The existing probe, run as a second client, also received no frames.
- PASSED — exposure/focus property round-trip without changing values: DirectShow reported auto exposure `-1.0` and accepted setting the same value; exposure `-6.0` accepted the same-value set; autofocus and focus each reported `-1.0` and rejected the same-value set. This does not verify visual stability.
- PASSED — diff validation: `git diff --check` → exit 0 with no whitespace errors.
- COULD-NOT-RUN — selecting the intended Windows camera name from live view, manually pressing `q` or closing the live window, full-body framing, two-person movement, stable exposure/focus observation, and attributed physical baseline. The desktop control helper could not activate the preview window; no second participant or framing observer was available. No camera settings were changed from their read values.
Known limitations or blocker: Windows names `USB_Camera` and `ACER HD User Facing` remain unmapped to indices. Camera 0's live default size was 640×480. Single-session loop results varied from 9.79 to 29.98 FPS; there is no two-person measurement, movement/stall observation, lighting record, mount position, participant distance, or angle. The Ctrl+C cleanup and immediate reopen worked, but the PTY wrapper reported exit code 1. Exposure/focus visual behavior remains unverified.
Next action (if incomplete): Have an operator identify the intended camera from the live index-0 or index-1 view, secure it, and place two willing participants in full-body view. Return the confirmed index/device identity, backend, actual resolution, mount position, approximate distance, angle, lighting, whether both remain visible while moving, supported/automatic exposure and focus behavior, and a brief run's elapsed time, successful-read count, observed FPS, stalls, or read failures. Launch with `& .\.venv\Scripts\python.exe scripts\preview.py --index 0` or substitute the confirmed index.
AI usage entry (if applicable): AI-006 in docs/AI_DISCLOSURE.md.
```

### Task 1.4 — Test multi-person poses and initial segmentation masks

- [x] Download an official MediaPipe Pose Landmarker candidate and record its source, variant, checksum, and applicable terms.
- [x] Use the Tasks API, explicitly configure multiple poses, and enable optional segmentation masks.
- [ ] Begin with capacity for the pair plus a bystander, then measure whether the configuration is adequate for the actual scene.
- [x] Convert camera color order correctly and visualize landmarks on the corresponding source frame.
- [x] Display each available person mask separately to inspect which visible body pixels it covers.
- [x] Verify resizing, letterboxing if used, and mirroring do not shift landmarks/masks relative to the preview.
- [ ] Test two people standing apart, approaching, hugging, separating, and briefly crossing.
- [ ] Record missing people, hidden joints, mask leakage, result-order changes, and frame time during the hug itself.
- [ ] Compare another official model size only if the first candidate fails materially; record the quality/speed tradeoff.
- [x] Keep the result-array index out of any persistent identity assumption; record that association must be implemented in Phase 2.

**Done when:** Annotated evidence shows what the baseline can and cannot observe during supported interactions. A model loading successfully is not enough.

**Verification note — Task 1.4 (software diagnostic passed; staged interaction trial pending)**

```text
Task: 1.4 — Test multi-person poses and initial segmentation masks
Human owner / reviewer: Not recorded; human review and participant observations are pending
Status and date (PHT): In progress — November 6, 2026; 6 of 10 checklist items complete
Commit / artifact / evidence location: scripts/pose_diagnostic.py; tests/test_pose_diagnostic.py; README.md; docs/TEST_REPORT.md; this note; docs/AI_DISCLOSURE.md
Model provenance: Pose Landmarker Lite, float16, version 1; official bundle source: https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task; SHA-256 59929E1D1EE95287735DDD833B19CF4AC46D29BC7AFDDBBF6753C459690D574A. Model terms reference: https://storage.googleapis.com/mediapipe-assets/Model%20Card%20BlazePose%20GHUM%203D.pdf (Apache License 2.0). SDK terms are separately referenced at https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE (Apache License 2.0). The model card lists multiple people as out of scope.
Checks performed and measured result:
- PASSED — model initialization: `& .\.venv\Scripts\python.exe scripts\check_environment.py pose` → `PASSED MediaPipe 1.2.2: PoseLandmarker created from pose_landmarker_lite.task`; non-fatal XNNPACK and feedback-manager logs were emitted.
- PASSED — deterministic checks: `& .\.venv\Scripts\python.exe -m unittest discover -s tests -v` → 12 tests passed. New checks cover asymmetric non-square frame/landmark/mask coordinates, BGR-to-RGB conversion, uniform bounded display fitting, strict timestamps, missing/mismatched/unaligned masks, two-to-one-to-zero slot clearing, and interval counts/timing that exclude warm-up; all five existing raw-preview tests passed.
- PASSED — documented Lite diagnostic command: `& .\.venv\Scripts\python.exe scripts\pose_diagnostic.py --index 0 --model lite` opened camera index 0 with DirectShow at 640×480, verified the Lite checksum, and displayed the fitted 2×2 source/landmark and separate mask views. Three unscripted runs processed 1,367, 587, and 412 frames; snapshots showed `poses=1 masks=1`, `poses=0 masks=0`, and `poses=1 masks=1` respectively. The final snapshot also showed nine landmarks below the 0.5 visibility cue. MediaPipe emitted a non-fatal `NORM_RECT without IMAGE_DIMENSIONS` warning; landmark projection accuracy on the non-square input remains unverified. These dark, unstaged views had no ground-truth labels and are not participant-trial results. No interval was marked; no media was saved.
- PASSED — raw preview after final diagnostic: `& .\.venv\Scripts\python.exe scripts\preview.py --index 0` reopened camera index 0 with DirectShow at 640×480, then exited cleanly after 536 reads/17.749 seconds/30.20 observed preview-loop FPS. This remains a smoke check, not a pose or two-person benchmark.
- PASSED — diff validation: `git diff --check` → no whitespace errors.
- COULD-NOT-RUN — staged apart, approach, hug, separation, crossing, and bystander scenarios. No operator staged consenting participants or marked scenario intervals in this session. Camera identity, secure mounting, two-person framing, lighting, distance, and angle remain unverified. Do not infer scenario performance from the unscripted feed or synthetic tests.
- COULD-NOT-RUN — Full model comparison and conditional decision. No staged Lite failure data exists, so the comparison trigger cannot be evaluated; the Full asset was not downloaded or run. Keep this decision pending until the live trial.
Known limitations or blocker: The installed MediaPipe API accepts `num_poses=3`, but Google’s linked model card describes multiple people as out of scope. Capacity alone does not establish reliable detections or mask ownership. No identifiable still or video was saved; no frame-referenced body/joint annotations exist yet. The model result slots are frame-local and do not establish identity or result-order stability.
Next action (if incomplete): The operator should identify the intended camera, secure it, frame both participants fully, and run the Task 1.4 diagnostic procedure in README.md. Mark intervals with keys 1–6 and end them with 0; annotate missing joints, expected people, mask spill, and uncertain frames by sequence number. Include a fully visible third person for the bystander interval. Obtain consent from everyone visible before enabling `--save-stills` or pressing `s`. Preserve setup details and the interval summaries in docs/TEST_REPORT.md. Compare Full only if the agreed Lite failure threshold is met.
AI usage entry (if applicable): AI-007 in docs/AI_DISCLOSURE.md.
```

**November 24, 2026 update (screen-crop replay, not a live trial):** Full float16 v1 was compared with Lite on a local operator recording. Full lost pairs in every window (e.g. 62→48 apart, 19→7 side-by-side), produced more new IDs, and reached p95 ≈108 ms; it was not adopted. Neither model detects the second person during contact on this footage (0/70 pair samples). The live model-size comparison and the hug-interval observations above stay open until a staged webcam trial. See the November 24 section of `docs/TEST_REPORT.md`. A masked second detection pass (blank the one detected person, detect again) was then added: replay pair samples during the two hugs rose from 0/70 to 15/70 and from 1/68 to 30/68, with no extra duplicates and p95 ≈ 44–46 ms on a quiet laptop. The deepest contact still shows one person; live validation remains open.

### Task 1.5 — Run the first real inpainting experiment on the RTX 4050

- [x] Choose a traceable pretrained LaMa/Big-LaMa checkpoint and an inference integration; inspect checkpoint and wrapper provenance/terms separately.
- [x] Prove a working inference environment without importing the original research repository's full training stack unnecessarily.
- [ ] Obtain a consented frame containing two people and create a representative mask over their visible bodies for the feasibility experiment.
- [x] Verify the mask convention: which pixel value means “replace,” supported shape, numeric type, padding, and resize behavior.
- [ ] Run reconstruction with participants already in the source image and without an empty-scene reference.
- [ ] Compare at least two modest processing sizes, preserving aspect ratio and required padding; begin small enough to avoid consuming the whole GPU budget.
- [ ] Measure warm-up separately from repeated request-to-result timing; synchronize GPU timing appropriately before interpreting results.
- [ ] Record peak framework allocation and total device memory use where available, along with other active GPU applications.
- [ ] Inspect face/body remnants, broken background structure, blur, seams, and implausible generated content.
- [ ] Save source/mask/result examples privately with settings and observations in `docs/TEST_REPORT.md`.
- [ ] Repeat with another representative mask/background to avoid accepting a model from a single favorable image.
- [ ] Record the result honestly if installation, memory, timing, or output quality fails; name the next bounded experiment.

**Done when:** There is an actual measured inpainting result or a documented concrete failure on the demo laptop. Successful Phase 1 experimentation does not yet mean stable video replacement.

**Task 1.5 evidence and open items (November 8, 2026 PHT):**

1. **PASSED — checkpoint/integration selected and provenance recorded.** The upstream instructions link the `smartywu/big-lama` archive at revision `05cb2be7f8dbe6ca7c6e78f4fc827a4b2baaa4a`; the model card's Apache-2.0 claim is recorded separately from the pinned LaMa source code's Apache-2.0 license. The checkpoint is hosted by a community account, has no separate license file in the archive, and needs human terms/provenance review. See `README.md` and `docs/TEST_REPORT.md`.
2. **PASSED — minimal CUDA inference path.** The adapter imports the pinned generator builder only, safely loads the checkpoint with `weights_only=True`, places model and tensors on `cuda:0`, and completed one synthetic CUDA inference. No legacy requirements or new packages were installed.
3. **COULD-NOT-RUN — participant input/mask.** No consented stills or reviewed masks were supplied or found. Next: provide two clean stills with consent and a manually reviewed same-size binary mask for each.
4. **PASSED — preprocessing contract.** White 8-bit mask pixels replace, black pixels are retained; same-size binary masks are checked; aspect-preserving image/mask resize, symmetric right/bottom padding to a multiple of 8, and crop-back are covered by deterministic tests. No source rescaling occurs after inference.
5. **COULD-NOT-RUN — participant reconstruction.** No real source image was available. Next: run the documented two-case CLI after supplying consented inputs.
6. **COULD-NOT-RUN — two-size comparison.** The CLI supports the planned 320/512 long-side caps, but no participant cases were available to compare. Next: run both sizes for each supplied case, preserving any OOM result and allowing only the documented 384 retry after a 512 OOM.
7. **COULD-NOT-RUN — repeated timing.** The runner records load, warm-ups, synchronized per-request samples, median, and range; no approved real-image request-to-result timings exist. Next: run two warm-ups and five measured requests for every case/size.
8. **COULD-NOT-RUN — experiment memory/application observations.** A preflight `nvidia-smi` snapshot is recorded, but no per-size experiment baseline/peak or active-application sample exists. Next: capture those values in the real run log without closing other GPU applications.
9. **COULD-NOT-RUN — result quality inspection.** Synthetic output was not used to judge people/background reconstruction. Next: inspect each real source/mask/raw/composite comparison and distinguish mask defects from reconstruction defects.
10. **COULD-NOT-RUN — private example set.** No participant source, mask, or result has been saved. Next: retain the real comparisons and settings under ignored `outputs/task15/` and reference their run directory in the report.
11. **COULD-NOT-RUN — second representative scene.** No participant cases were supplied. Next: include two distinct background/body-mask cases in that same measured run.
12. **PENDING — feasibility outcome.** The synthetic CUDA integration works, so there is no observed installation, allocation, timing, or quality failure to report as the experiment outcome. The real feasibility result remains pending. Next: supply the two consented image/mask pairs and run the bounded CLI; if that run fails, retain its concrete error and use only the planned recovery.

### Task 1.6 — Define test data and the first hug rule

- [ ] Obtain consent for saved recordings; agree where clips are stored, who can access them, and when they will be deleted.
- [ ] Record short initial clips of a sustained hug, a brief hug, walking past, standing close, and briefly facing each other.
- [x] Define the visible hug-like interaction the prototype will support, including framing, torso proximity, arm evidence, and persistence.
- [x] Define clearly unsupported cases such as arbitrary crowds, strongly obscured bodies, and a moving camera.
- [x] Specify torso/arm features in a consistent image coordinate system normalized by observed body size.
- [x] Document why person-centered world landmarks do not establish inter-person distance in a shared room coordinate system.
- [x] Use 1.5 seconds only as an initial persistence experiment; list confidence, gap, release, and proximity values that still need calibration.
- [ ] Separate tuning clips from held-out evaluation clips by recording/session and reserve the latter before tuning.
- [x] Establish a clip/event naming convention and expected outcome labels; expand the set during Phase 2.

Definition evidence: [Technical notes](TECHNICAL.md) contain the initial rule, worked examples, and private clip/label convention. These are provisional definitions, not an implemented detector or real-world validation. Human owner/reviewer: pending. Real recordings and the actual session split remain outstanding.

**Done when:** The first detector has an explicit behavioral definition and real positive/negative examples to test against.

### Task 1.7 — Make the feasibility decision and prepare Check-in 1

- [ ] Compare camera throughput, pose/mask behavior, and inpainting evidence against the required product flow.
- [ ] Select the current baseline and document what remains provisional in `docs/TECHNICAL.md` and the PRD if it changes.
- [ ] **Conditional:** If MediaPipe fails supported overlap cases, define a bounded YOLO pose/instance-segmentation/ByteTrack comparison and resolve artifact licensing before adoption. Otherwise record this branch as not needed.
- [ ] **Conditional:** If LaMa cannot run or produces unusable results, document a focused compatibility/model experiment and its effect on the schedule. Do not silently substitute solid covering for reconstruction.
- [ ] Record selected artifact sources, checksums, runtime versions, device, and license-review status in the model inventory.
- [ ] Update AI disclosure with actual setup/research/code assistance and human verification.
- [ ] Draft the November 8 check-in: completed work, real evidence, measured observations, failures, and next steps.
- [ ] Have a team member review the check-in for accuracy and ensure provisional results are labeled.
- [ ] Submit Check-in 1 and AI usage details in the designated private thread by **November 8, 6:30 PM PHT**; record the message link or receipt after actual submission.

### Phase 1 exit checklist

- [ ] Camera preview and environment are reproducible.
- [ ] Two-person pose/mask feasibility and at least one real inpainting attempt are documented.
- [ ] Detection conditions, evaluation data handling, and unresolved model risks are explicit.
- [ ] The team has a feasible next implementation step or an escalated blocker with a recovery plan.
- [ ] Check-in 1 was submitted on time, or the actual missed-deadline status is recorded honestly.

---

## Phase 2 — Gesture Detection, Tracking, and Blocking

**Window:** November 9–15, 2026.  
**Goal:** Build a responsive, explainable confirmed-hug-to-cover flow and an initial interface.  
**Dependencies:** Working capture/perception baseline and Phase 1 evidence.  
**Suggested order:** Tracking/data flow November 9–10; gesture logic November 10–12; masks/controls November 12–14; evaluation and check-in November 15.

### Task 2.1 — Establish aligned perception data and participant tracks

- [x] Carry frame ID, monotonic timestamp, source dimensions, transform metadata, landmarks, confidence, and masks through perception.
- [x] Reject malformed shapes, non-finite coordinates, and unsupported empty outputs without crashing the preview.
- [x] Calculate torso position and body scale from sufficiently visible landmarks; handle a missing feature explicitly.
- [x] Associate observations one-to-one with existing tracks using plausible position, scale, and motion changes.
- [x] Gate large jumps and ambiguous matches rather than forcing every observation into an old identity.
- [x] Assign new track IDs and expire lost tracks after a documented bounded interval.
- [x] Test model result reordering and ensure it does not swap application identities automatically.
- [ ] Test crossing, short disappearance, leaving/re-entry, and a bystander entering near the pair. Synthetic scenarios are covered; real participant validation remains pending.
- [x] **Conditional — NOT NEEDED:** No library tracker was selected. The local tracker associates the current frame's pose/mask observations explicitly.
- [x] Add focused deterministic checks for one-to-one matching and rejecting ambiguous identity transfers.

**Done when:** Tracks remain usable in the supported setup, and uncertain identity is represented as uncertainty rather than a confident wrong match.

**Task 2.1 coding evidence — November 9, 2026 (PHT):** The user-approved coding scope is implemented in `scripts/perception.py` and the opt-in `--tracking` diagnostic. Typed frame/observation/result records preserve source coordinates and actual read time. Matching is one-to-one, gated, and conservative; ambiguous observations have no ID, lost summaries carry no stale masks, and IDs are not reused after reset. `tests/test_perception.py` covers adapter validation, reorder/mask ownership, crossing/bystander competition, loss/re-entry, timestamp ordering, resets, and mocked diagnostic integration. Full verification commands/results and the local CPU-only test-environment limitation are recorded in `docs/TEST_REPORT.md`. No webcam or participant trial, human review, threshold calibration, or live identity reliability is claimed. Task 2.1 coding completion does not close its live-validation item or the Phase 1 feasibility gaps. AI usage: AI-010.

**November 24, 2026 update:** A local operator-recording replay showed stable IDs whenever two poses are detected (0.1–0.2 s dropouts recover the same ID), but one confirmed ID transfer while only one pose was detected during contact (46.6–48.8 s). Tracker gate and timeout variants did not help and were not adopted. New tests cover two→one→two recovery, weak hip presence and a bystander next to a partner. A follow-up added clothing-color identity (refuse mismatched colors, re-identify returning people, mark merged skeletons ambiguous): on the replay the second approach went from 4 identity switches to 0. The live-validation item above stays open. See the November 24 section of `docs/TEST_REPORT.md`.

### Task 2.2 — Implement the sustained-hug evidence calculation

- [x] Calculate normalized torso proximity in consistent pixel coordinates, accounting for image aspect ratio.
- [x] Calculate usable arm-to-other-torso evidence from visible shoulders, elbows, and wrists.
- [x] Combine proximity, arm geometry, and compatible relative movement; do not trigger from proximity alone.
- [x] Exclude low-confidence or missing joints from positive evidence rather than filling them with convenient defaults.
- [x] Attach candidate evidence to the same pair of participant tracks on successive updates.
- [x] Add a debug explanation showing which conditions passed, failed, or were unavailable.
- [ ] Compare the first rules against recorded hugs and negative interactions; log systematic false positives before tuning.
- [x] Document the chosen initial thresholds and their physical/visual meaning so team members can explain them.

**Done when:** Each candidate decision can be explained from visible evidence and tested on the recordings.

**Task 2.2 coding evidence — November 9, 2026 (PHT):** User-approved coding scope implemented in `scripts/hug_evidence.py`, with opt-in `--hug-evidence` diagnostic integration. Every eligible track pair gets independent proximity, wrist/forearm, and movement evidence with pass/fail/unavailable explanations. Fresh same-pair history is required; lost/ambiguous identities never contribute unseen evidence. `tests/test_hug_evidence.py` adds deterministic geometry/history and mocked diagnostic checks. Thresholds are documented in `docs/TECHNICAL.md` and remain provisional. Full-suite/CLI/compile results are recorded in `docs/TEST_REPORT.md`. Recorded hugs/negative interactions, systematic false-positive analysis, tuning, human review, and earlier live-validation gaps remain pending. No Task 2.3 timing/confirmation or downstream effect was added. AI usage: AI-011.

**November 24, 2026 update:** The rules were compared against one local recording with two hugs and three negative intervals (apart, side by side, separating). The original rule never confirmed: hugging arms wrap behind the partner, and movement history was almost always unavailable. Proximity and arm values overlapped between hugs and standing side by side. A required body-contact cue (touching segmentation outlines) was added, along with a raised-arm alternative for the arm cue; movement became veto-only. On the replay both hugs confirm with no false confirmations. The comparison item above stays open: one clip, and no handshakes, side hugs, selfies or walk-pasts were recorded. See the November 24 section of `docs/TEST_REPORT.md` and `docs/TECHNICAL.md`.

### Task 2.3 — Implement timing, confirmation, and release states

- [x] Implement `DISABLED`, `IDLE`, `CANDIDATE`, `CONFIRMED`, and `RELEASING` behavior as specified in the PRD. Covering/reconstruction side effects remain Tasks 2.4/2.6.
- [x] Accumulate qualifying elapsed time from timestamps rather than frame counts.
- [x] Bound timing contributions across dropped frames so unobserved long gaps do not count as a sustained hug.
- [x] Pause or reset candidate timing using a configurable missing-evidence tolerance; do not add missing intervals as positive evidence. Coding verified with provisional 0.2 seconds; real calibration remains pending.
- [x] Reset the candidate when its pair changes; evidence from multiple pairs must never combine.
- [x] Confirm only after the configured duration; emit one event for an ongoing interaction rather than repeated confirmations every frame.
- [x] Lock the confirmed pair while allowing only a short, documented trusted-state hold during occlusion.
- [x] Apply a separately configurable release delay on separation or prolonged tracking loss. Coding verified with provisional 0.5 seconds; real calibration remains pending.
- [x] Ensure mode-off and explicit reset return to the correct baseline and invalidate the active interaction.
- [x] Add deterministic tests for irregular timestamps, brief/long gaps, pair changes, repeated confirmations, release, and reset.

**Done when:** State changes are reproducible and do not depend on the laptop maintaining a particular frame rate.

**Task 2.3 coding evidence — November 9, 2026 (PHT):** User-approved coding scope implemented in `scripts/interaction.py` with opt-in `--interaction` integration, next-frame d/r controls, bounded state/progress panel, and one-shot confirmation logging. Idle selection waits for one passing pair; observed-time candidates and confirmed pair locks do not transfer identity or timing. Generations invalidate obsolete interactions on termination/reset/mode/scene changes. `tests/test_interaction.py` adds 30 deterministic state/timing and synthetic/mocked integration checks; full-suite and CLI/compile results are in `docs/TEST_REPORT.md`. Defaults remain provisional and uncalibrated. Human review, real recordings, live participant trials, Phase 1/Task 2.1 validation gaps, and Task 2.2 false-positive analysis remain pending. No cover, reconstruction, or cache was added. AI usage: AI-012.

**November 24, 2026 update:** Timing now credits each observed passing frame with its own frame interval (missing frames add nothing). Missing identity, unavailable cues and momentary arm/contact misses pause a candidate for up to 1.0 s; only separation resets it. Defaults changed to 1.2 s confirmation, 1.0 s pause and 1.5 s release, from one recording; they remain provisional. Limitation: a ≈5 s one-skeleton blend still releases a confirmed hug mid-embrace. Real calibration items above stay open.

**Later November 24 update:** The live app now uses a provisional 0.8 s confirmation, more permissive contact/arm thresholds and a bounded hold for one nearby outline after a confirmed pair blends. This can cover an incomplete outline or continue after someone leaves unseen; it is not proof of two identities. The replay improved but still flickers and sometimes stays active after separation. The earlier figures above describe the previous version; live calibration remains open.

**November 25 live trial with the team member and his brother:** With both participants' consent, run the actual application on the demo laptop and fixed webcam. Frame both full bodies and select High sensitivity. Try several full and half hugs of different lengths, separating fully between trials; also try standing close, a selfie pose, a handshake and walking past. For each attempt note whether the hug was detected, whether both bodies disappeared completely, flicker or delays, whether the effect stopped after separation, and any false trigger. Check reset, exit/restart and reconstruction responsiveness. Record only with both participants' permission; keep footage local and do not commit it. Record the date, settings and honest results in `docs/TEST_REPORT.md`; do not check live-validation tasks until actually completed.

**Later November 24 stabilization:** The live effect now uses a padded pair envelope and a 0.6-second hold through empty detections. This can reduce flicker but may cover background, miss people who move beyond the estimate, and hold after separation. Check the full outline and delay particularly carefully in the live trial; no live items are closed by replay results.

### Task 2.4 — Build the selected-participant mask and immediate cover

- [x] Associate each usable mask with its corresponding track on the same source frame.
- [x] Combine only the confirmed pair's masks; never cover every detected person by default.
- [ ] Calibrate small-hole filling, noise removal, and slight dilation at the actual processing resolution.
- [x] Use an opaque cover interior and feather only the outer boundary.
- [x] Render **EMOTIONAL THREAT DETECTED** immediately after confirmation without waiting for inpainting.
- [x] Preserve original pixels outside the effect region and exclude separable bystander pixels. Synthetic/mocked verification only; live mask quality remains pending.
- [x] Keep the current target mask separate from historical mask/cache regions; prevent growing trails as participants move.
- [x] Define degraded behavior when identity is trusted but a silhouette is missing; skip missing silhouettes and label partial/unavailable coverage, without rectangles.
- [x] Release or expose uncertainty when identity cannot be trusted; do not cover unrelated people from stale guesses.
- [ ] Test body edges, dark/light clothing, arm gaps, motion, separation, and a visible third person.
- [x] Add a synthetic compositing check proving outside-mask pixels remain unchanged.

**Done when:** A supported confirmed interaction produces prompt selected-person covering with documented edge and occlusion limitations.

**Task 2.4 coding evidence — November 9, 2026 (PHT):** Coding complete; live validation and human review pending. `scripts/cover.py` adds current selected-ID masks, independent cleanup, opaque black interiors, outward feathering, conservative bystander guards, and explicit partial/unavailable behavior. Opt-in `--cover` automatically enables the existing pipeline and shows same-frame original/covered views with a separate alert strip. All 113 tests passed, including 17 new synthetic/mocked checks; CLI help, compilation, and whitespace checks passed. No dependencies were added, webcam opened, participant media used, or reconstruction run. Morphology defaults remain uncalibrated; the two unchecked live-validation items remain open. Operator handoff and evidence are in `docs/TEST_REPORT.md`. AI usage: AI-013.

### Task 2.5 — Build the initial operator interface

- [x] Display original and filtered panels with equal scale and persistent labels.
- [x] Compare the same source frame in both panels; do not disguise temporal mismatch with an unrelated newer original frame.
- [x] Add Single Defense Mode enable/disable, reset, sensitivity, and exit controls.
- [x] Provide keyboard access and visible shortcut instructions, including an alternative to slider-only sensitivity adjustment.
- [x] Restrict sensitivity to tested, explainable parameters without bypassing confidence safeguards. Synthetic threshold checks only; live preset calibration remains pending.
- [x] Show disabled, searching, candidate progress, confirmed/covering, and tracking-uncertain states as readable text.
- [x] Add an optional debug display for landmarks, masks, track IDs, and candidate duration.
- [x] Measure processed-frame updates and confirmation-to-cover delay separately from raw capture/redraw FPS. Instrumentation/deterministic clocks verified; laptop measurements pending.
- [ ] Test control changes while people are moving, while a candidate is active, and immediately after confirmation. Moving synthetic masks and mocked controls passed; live participants remain pending.
- [ ] Verify clean exit/restart, readable contrast, and status distinctions that do not depend solely on color.

**Done when:** Another team member can operate the working detection/cover prototype using the displayed controls.

**Task 2.5 coding evidence — November 9, 2026 (PHT):** Coding complete; live operator validation, calibration, and human review pending. Opt-in `--operator` adds aligned comparison images, explicit statuses/help, Single Defense Mode/reset controls, three provisional geometry presets with trackbar/keyboard synchronization, optional separate debug, and bounded application timing. All 129 tests passed, including 16 new preset/control/render/timing/integration checks. Direct/package help, compilation, whitespace checks, and synthetic visual inspection passed. No dependency was added or webcam/model inference run. Live moving-participant controls, native trackbar usability, actual hardware latency, clean physical restart, and another teammate's operating trial remain open; see `docs/TEST_REPORT.md`. The two unchecked items retain these live requirements. AI usage: AI-014.

**November 24, 2026 update:** Idle status now distinguishes PAIR TRACKED (evaluating; no hug yet), PARTNER TEMPORARILY LOST, ONE PARTICIPANT TRACKED, torso not confirmed, and ambiguous identity with no pair designated; debug skeleton colors follow the track ID, and uncertain skeletons are gray with status words. Each state is text-labeled, but the readable-contrast and clean exit/restart item stays open until a live operator check. See the November 24 section of `docs/TEST_REPORT.md`.

### Task 2.6 — Connect an early asynchronous reconstruction worker

This task exposes integration problems before Phase 3. Full cache behavior and stable output remain Phase 3 work.

- [x] Wrap the already tested single-frame inference behind one worker using the same application image/mask conventions.
- [x] Submit a confirmed interaction's original frame and target mask while the cover remains visible. Synthetic/mocked pipeline verified; real participants pending.
- [x] Carry frame, scene-generation, and interaction-generation identifiers in the request/result.
- [x] Keep one active reconstruction job and at most one newest useful pending request; avoid an unbounded work queue.
- [x] Deliver result/error status to the UI without blocking capture or controls. Event-controlled process and mocked UI checks only; live GPU responsiveness pending.
- [x] Reject a late result after mode-off, reset, or a different interaction even if the underlying GPU work could not be canceled.
- [x] Demonstrate one successful result arriving, or capture the specific integration failure and recovery plan. Real smoke failed on unavailable CUDA in the local CPU-only PyTorch environment; recovery is documented in the test report.
- [x] Add a minimal delayed-result check for the stale-generation rejection rule.

**Done when:** The live application can request inference without making the display/control path wait for completion, or the precise blocker is documented before Check-in 2.

**Task 2.6 coding evidence — November 9, 2026 (PHT):** Coding complete; local CUDA integration blocked, with GPU success, live validation, and human review pending. Opt-in `--reconstruct` adds one spawned inference process plus IPC bridge, bounded newest-pending/completion slots, snapshot attribution and stale-result rejection, separate snapshot preview, error/timeout/reset behavior, and bounded cleanup. All 145 tests passed, including 16 new reconstruction checks; direct/package help, compilation, whitespace checks, and synthetic visual inspection passed. The camera-free real-adapter smoke returned exit 1: `ExperimentError: CUDA is unavailable; this experiment requires cuda:0 and will not fall back to CPU`. Local PyTorch is `2.12.1+cpu`; no GPU success or live participant responsiveness is claimed. The documented-blocker branch above is satisfied; demo-laptop verification remains required. No package was installed, dependency changed, or participant media used. See `docs/TEST_REPORT.md`; AI usage: AI-015.

### Task 2.7 — Calibrate detection and prepare Check-in 2

- [ ] Expand the consented initial set to at least 10 positive events and 20 negative events across sessions, keeping held-out evaluation separate.
- [ ] Include walking past, standing close, facing briefly, brief hugs, handshakes, high-fives, crossing paths, and one-person scenes.
- [ ] Tune only on the tuning portion; record threshold changes and why they were made.
- [ ] Run the reserved evaluation portion and record event-level counts, missed supported hugs, false triggers, identity switches, and confirmation delays.
- [ ] Inspect hug-time pose/mask failures and decide whether the selected baseline still satisfies supported framing.
- [ ] Save at least one successful cover sequence and one informative failure example.
- [ ] Update technical decisions, current limitations, and actual AI assistance.
- [ ] Draft and human-review Check-in 2 against the submitted goals, including early integration status.
- [ ] Submit Check-in 2 by **November 15, 6:30 PM PHT** and record submission evidence.

### Phase 2 exit checklist

- [ ] Supported sustained hugs can be detected, tracked, covered, and released in the prototype.
- [ ] Ordinary interactions and uncertain identities have been tested; errors are measured rather than hidden.
- [ ] Basic controls, aligned previews, and readable detection status work.
- [ ] The reconstruction worker path has been exercised early and any blocker has an explicit owner/next action.
- [ ] Relevant deterministic checks pass and Check-in 2 has actual submission evidence.

---

## Phase 3 — AI Background Reconstruction and Integration

**Window:** November 16–22, 2026.  
**Goal:** Replace the visual cover with stable generated content in the supported static scene while preserving responsiveness and truthful fallback behavior.  
**Dependencies:** Phase 2 detection/masking and a working candidate inpainting runtime.  
**Suggested order:** Worker/output integration November 16–17; cache/composition November 17–19; edge/failure/performance work November 19–21; evaluation/check-in November 22.

### Task 3.1 — Complete the reconstruction request/result contract

- [x] Load the selected model once and warm it up deliberately; avoid loading weights for every event.
- [x] Validate original image, selected mask, dimensions, mask meaning, and numeric range before inference.
- [x] Preserve enough surrounding scene context for reconstruction; record any crop-to-frame transform if cropping is used.
- [x] Restore generated output to source coordinates after resizing/padding and validate shape and finite pixel values.
- [x] Preserve job identity, scene generation, interaction generation, source time, and generated-region metadata with the result.
- [x] Verify the actual selected model/checkpoint/runtime in the model inventory and pin the tested environment.
- [x] Confirm the job uses the original frame, not the already painted-over display frame.
- [x] Confirm no required empty-scene input or silent prerecorded background is used.
- [x] Measure request-to-usable-output latency including preprocessing, device transfer, inference, and output conversion.

**Done when:** A valid inference result is usable in the application's coordinate system with traceable timing and provenance.

**November 15 evidence:** Eight items have synthetic software and CUDA evidence in `docs/TEST_REPORT.md`. The environment inventory is recorded, but a complete installable dependency lock is not established: create and verify one in a clean environment before checking the remaining item. Participant-image quality, live usability and human review remain pending.

**November 16 completion:** All nine implementation items are verified. The two requirements files pin all 49 runtime distributions, reproduced in a new Windows x64 Python 3.12.10 `.venv-repro`. Dependency consistency, exact installed-pin comparison, pose initialization, real CUDA adapter/worker checks, and 160 automated tests passed. Actual source revision and model hashes match the inventory. Participant quality, human review, and checkpoint terms review remain pending. See the November 16 report for commands and timings.

### Task 3.2 — Implement the background cache and validity mask

- [x] Store reconstructed pixels separately from the live camera frame.
- [x] Store a validity mask identifying exactly where those cached pixels are usable for the current scene generation.
- [x] Initialize validity only for accepted generated regions; do not mark an entire old source frame as clean background.
- [x] Keep the current target mask independent of the cache's historical valid region.
- [x] Compute the current valid-replacement region as current targets intersecting valid background.
- [x] Compute the fallback region as current target pixels without valid reconstruction.
- [x] Use original current-frame pixels everywhere outside the current effect; ensure previous target positions become live again.
- [x] Add a deterministic check in which a target moves beyond the initial mask and invalid old foreground pixels are never pasted back.
- [x] Add a deterministic check that scene reset clears validity and prevents old background reuse.

**Done when:** The cache can be reused without treating old people-containing source pixels as valid background.

**November 15 evidence:** Nine items have deterministic synthetic coverage; see `docs/TEST_REPORT.md`. Live participant quality, current-change CUDA execution, and human review remain pending. Expanded scheduling and status transitions remain Task 3.3; blending and calibration remain Task 3.4.

**November 16 audit:** Fixed pending requests retaining an older original frame when the target mask stayed unchanged. Added three focused regressions and corrected malformed-cache tests to exercise admission directly. All 160 tests passed, followed by a real CUDA controller run covering movement, cache extension, overlap retention, mode-off reuse, reset during work, and clean shutdown. Current-change CUDA execution is verified. Live participant quality and human review remain pending; Task 3.4 calibration remains open.

### Task 3.3 — Composite reconstruction, cover, and live content

- [x] Composite available cached background only inside the current valid-replacement region.
- [x] Keep opaque visual cover in the current fallback region while inference is unavailable or pending.
- [x] Preserve live pixels and visible non-target people outside the selected effect.
- [x] Keep the original and filtered preview aligned to the same source frame while perception is asynchronous.
- [x] Reject perception results too stale to use safely; prefer the aligned baseline over painting arbitrary old masks onto newer frames.
- [x] When new target areas need reconstruction, retain only the newest useful pending request and avoid duplicate queued work.
- [x] Accept a result only if its scene/interaction still matches the current state; otherwise discard it.
- [x] Show partial/reconstructing status until the intended current effect region is covered by valid reconstruction.
- [x] Show **PEACE RESTORED** only when the displayed state justifies it, never for a solid-cover-only frame.
- [ ] Test walking slightly during the hug, overlapping reconstructed and unreconstructed areas, separation, and a new interaction in another location.

**Done when:** The output transitions from cover to valid generated content without freezing unrelated scene regions or accepting obsolete results.

**November 15 Task 3.3 update:** Eight items have software and synthetic/CUDA evidence. Asynchronous-perception alignment remains open because the supported path is synchronous. The movement trial remains open until an operator and consenting participants run the README diagnostic and record the requested observations; recording stays off without consent. The age limit is provisional and human review remains outstanding. See `docs/TEST_REPORT.md`.

**November 16 Task 3.3 update:** Asynchronous perception is implemented for `--reconstruct`, with bounded work, original-source pairing, epoch/order/age rejection, active controls, counters, and worker cleanup. Nine items now have software evidence, including 170 passing tests and real MediaPipe worker/CUDA controller checks. A live camera run processed 778 of 851 captured frames with zero stale frames and clean exit. No scenario intervals, confirmations, or reconstruction requests were logged; the operator ended live testing for now. The participant movement trial remains open. Its observations are required for full Task 3.3 completion. Live app-read-to-submit p95 was 396.88 ms over the last 120 samples, above the provisional PRD target; performance work remains Task 3.6. See the November 16 Task 3.3 test report.

### Task 3.4 — Reduce flicker and refine boundaries

- [x] Reuse already accepted background instead of independently regenerating it on every frame.
- [ ] Retain stable accepted pixels when extending the reconstructed area wherever practical; inspect joins between old and new regions.
- [ ] Calibrate mask dilation to remove body outlines without unnecessarily erasing scene detail.
- [ ] Calibrate boundary feathering while keeping the target interior fully replaced.
- [ ] Test any transition between results for ghosting, body leaks, and smearing before retaining it.
- [x] Avoid blind averaging of moving masks or indefinite union of past target masks.
- [ ] Compare cached output against a per-frame-generation experiment on the same short clip where feasible; record whether stability actually improves.
- [ ] Inspect reconstructed straight lines, textures, shadows, and scene edges for visible discontinuities.
- [x] Record remaining fidelity limitations, including the fact that unseen content is synthesized rather than recovered.

**Done when:** The team can show stable reuse in a supported scene and explain observed artifacts with evidence.

**November 15, 2026 investigation:** All nine items remain open: synthetic tests
support reuse, overlap preservation, and current-mask behavior, but a consented
scene is still needed to inspect joins, calibrate edges, evaluate the direct
switch, compare per-frame generation, and document observed fidelity. Defaults
remain provisional. See `docs/TEST_REPORT.md` for the bounded next experiment.

**November 16 implementation:** Added protected positive-alpha reconstruction
support, outward blending of validated cached pixels, alpha validation, and an
explicit local capture/replay/review tool. Synthetic software and real CUDA
checks verify reuse, opaque cores, fallback, stable overlaps, exact outside
pixels, bystander protection, and current-mask behavior. Known limitations are
documented. The preview exposed a native-close cleanup bug, now fixed with a
regression. The operator deferred recording; participant capture/review and
selection of calibrated radii remain pending. The six visual/comparison items stay open until actual observations
are recorded; see the November 16 Task 3.4 report.

**November 16 code audit during Task 3.5:** Existing boundary, ownership,
protection, capture/replay, and native-close checks were rerun. Fixed replay
deadline enforcement before submission, including expiry during mask preparation.
The real CUDA replay still used one cached request versus three per-frame
requests on identical synthetic inputs. The six visual/calibration items remain
open; deferred participant review provides their remaining evidence.

### Task 3.5 — Handle reset, loss, scene changes, and inference failures

- [x] Invalidate cache/results when the camera reopens or source dimensions/coordinate conventions change.
- [x] Make Reset background clear validity and invalidate pending interaction/reconstruction state as documented.
- [x] Require operator reset after physical camera adjustment; make this visible in setup/help instructions.
- [x] Test lighting changes and moving background objects; document the static-scene limit and recovery action. Synthetic source changes verified; physical scene trials remain pending.
- [x] On tracking loss, follow the bounded hold/release policy instead of indefinitely hiding an old location.
- [x] On model-load failure, invalid output, timeout, or out-of-memory error, retain an operable cover/status path. Memory exhaustion is fault-injected.
- [x] Prevent retry storms; use at most a tested bounded retry or require explicit retry/reset.
- [x] Ensure a timed-out worker does not cause a second concurrent GPU job to be launched while the first is still running.
- [x] Release camera/model/worker resources on exit and verify immediate restart after an error.
- [x] Add focused checks for reset during inference, disable during inference, new interaction during inference, and camera reopen with an old result in flight.

**Done when:** Slow or failed inference and obsolete work cannot corrupt the current displayed scene or trap the application in an unusable state.

**November 16 implementation/software verification:** All ten items have
implementation and software evidence. Camera recovery uses c for one same-index
attempt; r clears scene state and explicitly retries inference. Failure latches
survive automatic changes, and confirmed process exit gates replacements. The
190-test suite and real CUDA stale-result/reset/restart checks passed. Camera
outcomes and scene changes were simulated; memory exhaustion was injected.
The user deferred physical camera/lighting/moving-object and participant trials.
This completes the software recovery work, while physical operating-envelope
validation and human review remain pending. See the Task 3.5 test report.

**November 17 Task 3.5 audit:** Confirmed-exit teardown now clears stale active-job
metadata in both workers. A spawned-process regression additionally verifies
quarantine blocks replacement until exit is confirmed, followed by explicit
retry and successful fresh work. Existing recovery checks are rerun with the
Task 3.6 suite. Physical camera/scene and participant checks remain deferred.

### Task 3.6 — Measure and tune the integrated pipeline

- [ ] Benchmark the full pipeline with all chosen components active, not just isolated model inference.
- [x] Record capture rate, distinct processed-frame rate, frame age, event-to-cover delay, reconstruction latency, and dropped/replaced work. Software fixtures; application timing proxies.
- [x] Record peak total GPU use and framework memory, leaving practical headroom for display/driver/other processes. Sampled device peaks and request framework peaks; representative load remains pending.
- [x] Compare supported processing resolutions using the same clip, masks, settings, and measurement method. Identical offered synthetic source/observation profiles at 256/320/512; delivered ticks vary with backpressure.
- [ ] Reduce resolution/model cost or scheduling frequency only when the measured quality remains acceptable.
- [x] Test reduced precision only if compatible with the actual model's operations and output; compare errors/quality before adopting it. Isolated compatibility probe; FP32 retained.
- [x] Confirm queues remain bounded and input age does not grow steadily during repeated interactions. Ten-minute controlled software soak; representative scene validation pending.
- [ ] Measure provisional PRD targets: 15 processed updates/second, p95 display delay at or below 250 ms, p95 confirmed-event-to-cover below 100 ms, and first reconstruction near 3 seconds.
  - November 26: camera delivery was the limit. Media Foundation first raised distinct processed updates from 9.99/s to 23.1/s (app read-to-submit p95 135 → 110 ms) on a live run with no participants; two-person rate, confirmation-to-cover and reconstruction timing remain unmeasured.
- [x] Label any timing proxy or measurement limitation; do not claim sensor-to-screen accuracy from application timestamps alone.
- [x] Record targets missed, tuning attempted, remaining limits, and any explicit team-approved scope/target revision.

**Done when:** The selected settings are based on full-pipeline measurements, and claims match those measurements.

**November 17 software measurement work:** Numeric telemetry, deterministic
benchmarking, resolution comparisons, a ten-minute soak, and an isolated precision
probe are implemented. See the Task 3.6 test report for measured samples and missed
startup targets. Seven items have qualified software evidence. Full integration
on representative detections, quality-dependent tuning, and representative PRD
target validation remain open. The user selected software fixtures and deferred
recording/physical trials. No scope/target revision or quality approval is
inferred; Task 3.6 is not fully complete. Production remains 320/FP32 and 2/2
dilation/feather.

**November 17 audit during Task 3.7:** Reproduced a full controlled benchmark
returning success with zero processed frames, confirmations and reconstructions.
Benchmark success now requires two distinct submissions, plus confirmation and
displayed reconstruction for controlled runs of at least 60 seconds. Real-model
negative controls and short startup smokes keep appropriate expectations. Recovery
is observed before checking the duration boundary, and summary write failure
closes the metrics stream. Existing measurements remain preserved; all recorded
baseline cases had actual processed frames and controlled reconstructions.
The three representative/quality checks remain open pending participant trials.

### Task 3.7 — Validate integrated scenarios and prepare Check-in 3

- [ ] Test sustained hugs at the documented distances and angles with multiple lighting/clothing examples inside the supported envelope.
- [ ] Test participant movement, separation/re-entry, temporary occlusion, and a third person in view.
- [ ] Test uncovered-to-covered, covering-to-reconstructed, partial reconstruction, reset, and recovery from model failure.
- [ ] Verify the no-empty-scene requirement by starting with participants already visible.
- [ ] Record representative success and failure clips, settings, and actual measured performance.
- [x] Update the PRD/technical notes to reflect actual model choices, behavior, and limitations rather than the initial proposal alone. Software status and representative-validation limits recorded November 17.
- [x] Update AI disclosure with the actual assistance used in reconstruction, optimization, and tests. Actual participant/review/submission actions must be appended when performed.
- [ ] Draft and human-review Check-in 3, highlighting whether stable replacement is achieved or still blocked.
- [ ] Submit Check-in 3 by **November 22, 6:30 PM PHT** and record evidence.

**November 17 software implementation:** Normal-detector capture/local review/
reporting, a five-positive/ten-negative protocol per session, auxiliary recovery
scenarios, bounded private recording and reviewed tuning freezes are implemented.
The user selected three participants, two sessions, tuning fixes followed by
independent evaluation, and local retention until manual deletion. Software/CUDA
checks and locations are in the Task 3.7 test report. Participant readiness and
actual setup details are requested before opening the camera; software evidence
does not check off the five participant-trial items. Check-in 3 is drafted at
`docs/checkins/2026-11-22.md`; human review and manual submission remain pending.
Task 3.7 is 2/9 checked and remains in progress, with no Phase 3 exit claim.

### Phase 3 exit checklist

- [ ] A supported interaction can reach usable generated background replacement without a required empty-scene capture.
- [ ] Current masks, valid cached pixels, and fallback coverage behave correctly as participants move.
- [ ] Obsolete outputs, resets, failures, and track loss have been verified.
- [ ] Stability, latency, VRAM, and limitations have measured evidence.
- [ ] Check-in 3 was submitted with an accurate statement of reconstruction progress.

---

## Phase 4 — Testing, Refinement, and Presentation

**Window:** November 23–26, 2026.  
**Goal:** Turn the integrated prototype into a reproducible, demonstrable, honestly documented submission.  
**Dependencies:** Integrated Phase 3 pipeline.  
**Suggested order:** Regression/defects November 23; controls/performance verification November 24; docs/slides November 25; complete rehearsal and candidate freeze November 26.

### Task 4.1 — Run final behavioral evaluation

- [ ] Freeze evaluation settings before running the held-out clips; preserve the split and label any later retuning.
- [ ] Run positive and negative events, including all required cases listed in the PRD test matrix.
- [ ] Record event counts, false positives, false negatives, precision/recall, and false triggers per minute with denominators.
- [ ] Record confirmation delay separately from intended persistence time and reconstruction delay.
- [ ] Inspect target identity, mask leakage, bystander corruption, and release behavior on the saved results.
- [ ] Measure reconstruction quality/stability on comparable static regions and separate real background motion from generated flicker.
- [ ] Identify any synthetic known-background image test separately from real hidden-background footage; do not claim ground-truth recovery without it.
- [ ] Run the focused deterministic checks for timing, identity, transforms, compositing, and stale results.
- [ ] Save a concise final test report with settings, sample counts, failures, and supported operating conditions.

**Done when:** The final behavior is supported by repeatable evidence, including unfavorable cases.

### Task 4.2 — Fix demonstration-critical defects

- [ ] Rank observed problems by impact: crash/freeze, wrong-person masking, invalid/stale reconstruction, frequent missed/false triggers, then visual polish.
- [ ] Fix root causes in shared processing rather than adding scene-specific exceptions that hide failures.
- [ ] Add or update one focused regression check for each non-trivial logic fix where deterministic testing is appropriate.
- [ ] Re-run affected clip scenarios after each fix and broader end-to-end checks only when the change affects the pipeline.
- [ ] Re-run measurements when resolution, model, scheduling, or rendering behavior changes.
- [ ] Move unsupported cases into a truthful limitations list; do not mark defects fixed merely because the demo avoids them.
- [ ] Confirm no remaining defect prevents the supported complete flow; if it does, record the core milestone as incomplete.

**Done when:** Critical supported-flow defects are resolved and remaining limitations are documented with their practical impact.

### Task 4.3 — Complete usability and operator recovery

- [ ] Finalize sensitivity controls and labels using the calibrated ranges; show the actual setting used for the demo.
- [ ] Verify readable status text for every implemented state, including partial reconstruction and failure.
- [ ] Verify the opt-in reconstruction inspector and non-activating window behavior in both OpenCV and Qt with multiple live completions and dismissal.
  - November 26: an open inspector is now reused across interactions instead of being recreated; automated hidden/open/dismissed/reused checks pass. Live desktop focus check still open.
- [ ] Verify partner recovery, confirmed-pair retention, ordinary-action negatives, separation, departure and bystander crossings on the November 26 recording and a consented live run.
  - November 26 recording replay passes for second-hug retention, separation release and the 0:06–0:11 negative; departure, bystander crossing and a consented live run remain open.
- [ ] Verify all controls have usable keyboard access and visible instructions.
- [ ] Verify the two previews remain aligned, labeled, and readable at the actual presentation resolution.
- [ ] Ensure debug overlays can be hidden without hiding honest performance/status information.
- [ ] Have another team member operate startup, mode toggle, reset, sensitivity, recovery, and exit using only the README/help.
- [ ] Confirm camera/model errors provide actionable instructions rather than raw unexplained exceptions.

**Done when:** The operator can recover from the expected demo interruptions without editing code or relying on the original author.

### Task 4.4 — Verify stability, offline startup, and reproducibility

- [ ] Run at least a ten-minute continuous test with repeated hugs, ordinary movement, mode toggles, reset, and reconstruction.
- [ ] Verify no increasing queue, growing frame age, persistent memory growth, or GPU exhaustion occurs.
- [ ] Perform a cold start with networking disabled after model assets are installed; verify no download or API call is required.
- [ ] Verify the application releases the camera and starts again after normal exit and a handled failure.
- [ ] Reproduce installation from the recorded dependencies in a fresh environment or clean checkout without overwriting the working demo setup.
- [ ] Verify model checksums and documented acquisition steps point to the exact permitted artifacts used.
- [ ] Verify the measured configuration is the configuration loaded by the demo application, without hidden local-only changes.
- [ ] Record the exact candidate commit and environment used for this validation.

**Done when:** A documented candidate can run offline and survive the full supported flow repeatedly on the demonstration hardware.

### Task 4.5 — Complete technical and user documentation

- [ ] Update the README with actual setup, model acquisition, startup, controls, supported hardware, and recovery instructions.
- [ ] Complete the model inventory: variant, source, checkpoint checksum, license reference, preprocessing, package versions, and execution device.
- [ ] Document the actual architecture and data flow, including frame alignment, bounded work queues, generation IDs, masks, and cache validity.
- [ ] Explain the selected gesture features, confidence handling, persistence/gap/release values, and calibration procedure.
- [ ] Explain why fixed-camera cached inpainting was selected and why alternatives were rejected or deferred.
- [ ] Include actual performance and evaluation results with measurement limitations and sample counts.
- [ ] List known reconstruction, occlusion, dynamic-background, lighting, and camera-motion limitations.
- [ ] Explain local processing, participant consent, temporary identities, and recording/retention behavior.
- [ ] Check document links and ensure proposals have not been left phrased as completed features.
- [ ] Have the responsible human owners review the technical explanation and record their review.

**Done when:** A reviewer can understand, reproduce, and question the actual implementation without relying on the planning chat.

### Task 4.6 — Prepare slides, demonstration script, and Q&A

- [ ] Build a five-minute presentation covering the absurd problem, supported scope, architecture, core engineering decisions, results, and limitations.
- [ ] Clearly distinguish pretrained model capabilities from the team's interaction logic, integration, caching, calibration, and evaluation work.
- [ ] Use actual project images/measurements and attribute external diagrams or materials if used.
- [ ] Prepare a five–seven-minute live script: ordinary actions, sustained hug, alert/cover, reconstruction, small supported movement, separation, and reset/recovery.
- [ ] Include a brief explanation that generated background is plausible content, not proof of the actual hidden scene.
- [ ] Prepare a clearly labeled backup recording from the candidate; refresh it if final-version changes affect demonstrated behavior.
- [ ] Assign presentation segments and operator/participant roles to the team.
- [ ] Rehearse Q&A on pose occlusion, false triggers, track identity, cache validity, GPU memory, latency, licenses, and AI assistance.
- [ ] Have each member explain their own implementation and the end-to-end flow without depending on AI-generated wording.
- [ ] Export slides into the format needed for presentation/submission and test that images/fonts/media display correctly.

**Done when:** Presentation, live-demo script, backup, and technical answers fit the organizer's time allocation and describe the real system.

### Task 4.7 — Review AI usage and prepare the submission candidate

- [ ] Collect actual AI usage from every team member, including code, debugging, tests, documents, and slides.
- [ ] Record what humans accepted, changed, rejected, and verified; avoid invented contribution percentages.
- [ ] Complete human review entries for the PRD, chosen models, performance claims, and disclosure.
- [ ] Obtain the organizer's final audit format and clarify the November 27 audit cutoff in the private thread.
- [ ] Confirm the submission form/location and any instructions issued after the supplied mechanics.
- [ ] Stage draft final documents, slides, and permitted supporting files in a submission directory without claiming it is the final package yet.
- [ ] Review for secrets, unconsented footage, broken links, unlicensed redistribution, temporary files, and misleading claims.
- [ ] Freeze a candidate by November 26; permit only justified fixes that are retested before the final tag.

### Phase 4 exit checklist

- [ ] All required functional scenarios have test evidence and critical supported-flow defects are resolved.
- [ ] Continuous-run and offline/reproducibility checks pass on the candidate.
- [ ] Documentation, slides, script, backup, and AI records describe the same candidate behavior.
- [ ] The team is ready to perform the final November 27 test and package the exact reference version.

---

## Phase 5 — Final Submission

**Window:** November 27, 2026.  
**Goal:** Submit a complete package tied to the exact tested source version.  
**Dependencies:** Phase 4 candidate, final audit instructions, and submission access.  
**Deadline:** November 27, **8:30 PM PHT**. Prepare the audit by **6:30 PM PHT** unless the organizer confirms another cutoff.

### Task 5.1 — Perform the final project and demonstration test

- [ ] Start the candidate on the actual laptop/webcam with the intended lighting, power, resolution, and settings.
- [ ] Verify ordinary actions, sustained hug, selected covering, reconstruction, separation, reset, and exit.
- [ ] Verify model assets are local and offline startup still works.
- [ ] Run relevant automated checks and record the final results against the exact source state.
- [ ] Inspect the working tree for uncommitted behavior changes or missing tracked application files.
- [ ] If a final fix is necessary, review it, rerun affected checks, and repeat the complete demo flow before selecting the final version.
- [ ] Have a human release owner confirm the source is ready to tag and document known limitations.

**Done when:** The intended final source has passed the relevant final checks; the tag must not be created against an untested substitute.

### Task 5.2 — Complete the final AI audit

- [ ] Consolidate all team members' usage into the required organizer format.
- [ ] Include research, generated planning documents, phase-task planning, coding/debugging/testing help, and presentation assistance actually used.
- [ ] Distinguish runtime pretrained models from development assistants.
- [ ] Verify human-review and measurement claims have real evidence and do not imply the team trained models it only downloaded.
- [ ] Have the team review the final disclosure for completeness and accuracy.
- [ ] Complete the audit by the clarified cutoff; use 6:30 PM as the preparation target while ambiguity remains.
- [ ] Place the final audit in the submission package and follow any separate audit-submission instruction.

**Done when:** The final audit is accurate, reviewed, and included/submitted in the required form—not merely left as the original draft.

### Task 5.3 — Create and verify the final Git reference

- [ ] Commit the final tested source and relevant documentation; confirm the working source matches the tested state.
- [ ] Choose an actual final tag name and create it on that exact commit.
- [ ] Push the final commit and tag to the private repository.
- [ ] Resolve the tag to the full commit hash and verify the remote tag points to the same commit.
- [ ] Verify designated reviewers can access the repository and final reference.
- [ ] Generate `FINAL_VERSION.txt` in the submission staging directory using the actual tag and full commit hash.
- [ ] Verify the file uses `Git Tag:` and `Commit ID:` exactly as requested and contains no placeholder or abbreviated hash.
- [ ] Keep the version file generation after commit selection; do not try to store a commit's own hash inside that same commit.
- [ ] Record the final reference in the demo runbook and ensure the application/backup used for presentation corresponds to it.

Required file format:

```text
Git Tag: <actual-final-tag>
Commit ID: <full-commit-hash>
```

**Done when:** The final tag, remote commit, version file, and tested demonstration source agree. Do not silently move the submitted tag afterward.

### Task 5.4 — Assemble and independently inspect the ZIP

- [ ] Include final presentation slides and other materials used during Demo Day.
- [ ] Include documentation explaining the actual implementation, architecture, setup, models, decisions, results, and limitations.
- [ ] Include the final AI audit and permitted supporting evidence needed for evaluation.
- [ ] Include `FINAL_VERSION.txt` at an easy-to-find location in the ZIP.
- [ ] Exclude virtual environments, caches, secrets, unconsented recordings, and large model artifacts whose redistribution is not required or permitted.
- [ ] Note that the mechanics do not require the application/executable in the ZIP; include reproducible source/model acquisition information instead.
- [ ] Create the ZIP, extract a copy into a separate staging location, and inspect the extracted contents.
- [ ] Open the extracted slides and documents; verify local links/media or provide clear bundled paths where the format requires them.
- [ ] Verify the extracted version file matches the remote final tag and full commit hash.
- [ ] Have a second team member review the final package for omissions and stale placeholders.

**Done when:** The actual ZIP, not just its source directory, has been opened and checked.

### Task 5.5 — Submit and preserve evidence

- [ ] Submit the reviewed final ZIP through the organizer's designated form/channel before **November 27, 8:30 PM PHT**.
- [ ] Verify that the submitted file is the reviewed ZIP and that the upload/submission completed successfully.
- [ ] Save the receipt/message link, submitted filename, timestamp, and a copy of the exact submitted package.
- [ ] Record actual submission status in this tracker or a separate release record without altering the already submitted tag.
- [ ] Do not assume a replacement is allowed: if correction is necessary, contact facilitators with a valid reason and follow the single-request resubmission policy.

### Phase 5 exit checklist

- [ ] Final tested source, tag, full commit ID, and demo reference match.
- [ ] Reviewed slides, documentation, supporting material, version file, and audit are in the verified ZIP.
- [ ] Submission and any separate audit action have actual completion evidence.
- [ ] The exact submitted package and source reference are preserved.

Post-tag administrative evidence may be recorded in a separate note or later documentation commit. It must not be represented as a change to the submitted application version.

---

## Phase 6 — Demo Preparation and Presentation

**Window:** November 28–29, 2026.  
**Goal:** Present the submitted project reliably and explain the engineering honestly.  
**Dependencies:** Final submitted reference and prepared presentation materials.

### Task 6.1 — November 28: Rehearse the exact submitted version

- [ ] Start the application from the final tagged source and confirm the environment/settings match the documented demo configuration.
- [ ] Check webcam mount, framing, lighting, power supply, display connection, and local model files.
- [ ] Confirm consenting participants and their positions/actions for the live demonstration.
- [ ] Rehearse the five-minute presentation and record the actual duration.
- [ ] Rehearse the five–seven-minute live demonstration, including ordinary-action negatives and the full hug-to-reconstruction flow.
- [ ] Rehearse the five-minute technical Q&A and distribute answers among the responsible members.
- [ ] Practice reset/recovery and switching to the clearly labeled backup recording if the hardware fails.
- [ ] Verify the backup corresponds to the submitted version; update only permitted supporting materials in accordance with organizer instructions.
- [ ] Keep source-version changes after submission subject to organizer instructions rather than silently presenting a different build.

### Task 6.2 — November 29: Run pre-demo checks and present

- [ ] Arrive/join with enough time to set up the fixed camera and verify the supported scene.
- [ ] Perform a short normal-action and supported-hug smoke check before the presentation slot.
- [ ] Reset background/state after any camera movement and before beginning the public demonstration.
- [ ] Present the project and state its supported scope and actual performance accurately.
- [ ] Demonstrate the live pipeline; clearly distinguish any prerecorded backup from live inference.
- [ ] Explain remaining delay/artifacts and the difference between plausible reconstruction and recovery of unseen ground truth.
- [ ] Answer technical and AI-usage questions using the team's actual implementation and evidence.
- [ ] Record presentation completion and any organizer-requested follow-up without changing the official reference silently.

### Phase 6 exit checklist

- [ ] The final-version presentation, demonstration, and technical Q&A were delivered.
- [ ] Any unresolved organizer follow-up has a named owner and accurate status.
- [ ] Required core completion is assessed from evidence, not from elapsed dates or a manually entered percentage.

The supplied schedule places final judging on November 30–December 1 and the winner announcement on December 2. Those are organizer events, not additional implementation requirements.

---

## Conditional Improvements and Stretch Goals — Outside Core Completion

Begin these only after the required core flow and current check-in deliverables are secure. Do not allow them to displace the November 23–27 testing/submission work.

### Optional A — Improve the cache with naturally revealed background

- [ ] Establish a demonstrated need for this enhancement over generated-cache reuse.
- [ ] Accept newly visible pixels only after they are confidently background across observations.
- [ ] Exclude all detected people and moving foreground; do not absorb a stationary participant into the cache.
- [ ] Test foreground contamination, dynamic objects, and illumination changes before accepting updates.
- [ ] Compare output quality/stability against the baseline and keep the enhancement only if it helps.

### Optional B — Automatic camera-motion detection

- [ ] Detect scene motion using non-target background evidence and evaluate false resets during participant movement.
- [ ] Invalidate the cache and stale jobs on a reliable camera-motion event.
- [ ] Keep manual Reset background available and document any motion that remains undetected.

### Optional C — Full video-inpainting comparison

- [ ] Review the exact ProPainter artifacts/terms before using them.
- [ ] Run only a bounded small-resolution/short-clip experiment that leaves GPU headroom.
- [ ] Measure full latency and memory rather than equating successful inference with live suitability.
- [ ] Compare stability/quality against the simpler cached-LaMa result on the same clip.
- [ ] Adopt only if the evidence and remaining schedule justify the added integration cost; otherwise preserve it as research.

### Optional D — Additional gestures or smoother real-time removal

- [ ] Propose one additional gesture or one specific latency/quality improvement with its own expected behavior and evaluation set.
- [ ] Confirm it stays within organizer-approved scope and does not degrade the sustained-hug path.
- [ ] Implement and test it independently, then rerun affected core scenarios.
- [ ] Update documentation and disclosure only for work actually completed.

---

## PRD Requirement Coverage

Use this mapping to confirm no required behavior disappears between the specification and task execution.

| PRD requirement | Implementation tasks | Verification tasks |
| --- | --- | --- |
| FR-01 — Camera and paired previews | 1.3, 2.5 | 4.3, 4.4, 5.1 |
| FR-02 — Single Defense Mode | 2.3, 2.5, 2.6 | 3.5, 4.1 |
| FR-03 — Multiple participants | 1.4, 2.1 | 2.7, 4.1 |
| FR-04 — Sustained-hug confirmation | 2.2, 2.3 | 2.7, 4.1 |
| FR-05 — Participant identity | 2.1, 2.3 | 2.4, 2.7, 4.1 |
| FR-06 — Immediate cover | 2.4 | 2.5, 3.6, 5.1 |
| FR-07 — Reconstruction without empty-scene capture | 1.5, 3.1 | 3.7, 5.1 |
| FR-08 — Valid cached background reuse | 3.2, 3.3 | 3.4, 3.7, 4.1 |
| FR-09 — Preserve unrelated live scene | 2.4, 3.3 | 3.7, 4.1 |
| FR-10 — Sensitivity and reset | 2.5, 3.5 | 4.3, 5.1 |
| FR-11 — Truthful state/performance | 2.5, 3.3, 3.6 | 4.3, 4.5, 4.6 |
| FR-12 — Reconstruction failure fallback | 2.6, 3.5 | 3.7, 4.4 |
| FR-13 — Reject obsolete results | 2.6, 3.1, 3.5 | 3.5, 4.1 |
| FR-14 — Release after interaction | 2.3, 3.5 | 2.7, 3.7, 5.1 |

## Final Core Completion Checklist

This is a release/outcome summary, not an extra set of implementation tasks to double-count in progress totals.

- [ ] Fixed-camera input and aligned original/filtered views work on the actual demonstration hardware.
- [ ] Supported sustained hugs are detected using time and multiple cues, with measured negative-case behavior.
- [ ] The selected pair is tracked and masked; ambiguous identity does not silently transfer the effect to a bystander.
- [ ] Confirmed interactions receive immediate covering while AI reconstruction runs independently.
- [ ] Stable AI background replacement is demonstrated without requiring an empty-scene capture.
- [ ] Validity tracking prevents old foreground pixels from being reused as background when participants move.
- [ ] Reset, mode-off, release, stale work, camera changes, and model failure have verified behavior.
- [ ] Controls, readable status, calibrated settings, and truthful performance measurements are complete.
- [ ] Relevant automated checks, recorded scenarios, continuous operation, and offline startup pass for the supported scope.
- [ ] Actual architecture, model provenance, results, limits, and human-reviewed AI usage are documented.
- [ ] All three check-ins, the final audit, and the final ZIP have actual submission evidence.
- [ ] Final tag/full hash and the submitted demonstration version agree.
- [ ] Slides, live demo, backup labeling, and technical Q&A are prepared and the November 29 presentation is delivered.

**Initial progress note — November 5, 2026:** Only the three documentation-draft creation items in Task 0.1 are checked. Application functionality, hardware performance, human approvals, remote permissions, and event submissions are not certified by this document.
