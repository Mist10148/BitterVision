# BitterVision — AI Assistance Disclosure and Usage Log

| Field | Value |
| --- | --- |
| Team | Team Cyfer |
| Prepared | November 8, 2026 |
| Status | Working disclosure; human review and organizer-specific audit format pending |
| Related document | [PRD](PRD.md) |

## 1. Purpose

This document records AI assistance actually used in planning and developing BitterVision. It also provides a continuing log for the weekly check-ins and final AI audit. It is not a certification that all team activity complies with the competition rules, and it does not replace an organizer-provided form.

The supplied Wackathon mechanics allow AI-assisted coding and agentic tools, require participants to understand and own their implementation, and prohibit delegating the majority of development to autonomous agents while presenting the result as the team's own engineering.

The team must disclose meaningful assistance honestly, including generated documentation. Human ownership must be demonstrated by actual decisions, implementation work, review, calibration, and testing rather than by changing the wording of this disclosure.

## 2. Assistance observed so far

The following record covers the visible BitterVision planning and environment-setup work. It does not account for unknown work in other chats, tools, or team members' environments.

| ID | Date (PHT) | Tool | Request and assistance | Result | Verification/review status |
| --- | --- | --- | --- | --- | --- |
| AI-001 | November 5, 2026 | OpenAI Codex assistant | Read the supplied project proposal and noted the team's estimated timeline and milestones. | Planning acknowledgement and scope summary in chat. | Checked against the supplied text; no independent organizer verification. |
| AI-002 | November 5, 2026 | OpenAI Codex assistant using web search and Context7 documentation tools | Researched a feasible fixed-camera implementation for the stated RTX 4050 6 GB laptop. Consulted MediaPipe, LaMa, ProPainter, Ultralytics, and GitHub documentation. Read the mechanics and inspected the initial local repository. | Recommendations for pose/masks, temporal gesture rules, participant association, immediate covering, cached inpainting, testing, and competition preparation. | Sources consulted; no installation, inference, hardware benchmark, camera test, or license clearance performed. |
| AI-003 | November 5, 2026 | OpenAI Codex assistant | At the user's request, drafted the PRD and this AI disclosure from the supplied materials and prior research; added README links. | `docs/PRD.md`, `docs/AI_DISCLOSURE.md`, and documentation links in `README.md`. | AI-authored draft. Repository/document checks do not constitute human approval or hardware validation. Team review pending. |
| AI-004 | November 5, 2026 | OpenAI Codex assistant | At the user's request, inspected examples of their earlier phase-task format and converted the BitterVision PRD/submitted timeline into detailed phased checkboxes, validation steps, check-in tasks, and submission/demo steps. | `docs/PHASETASK.md`, README navigation, and this disclosure entry. | Planning/documentation assistance only. Future implementation, benchmarks, human reviews, permissions, and submissions remain unverified. |
| AI-005 | November 6, 2026 | OpenAI Codex assistant | Implemented the approved Task 1.2 setup plan: created an isolated Python environment, installed and checked computer-vision and CUDA packages, downloaded and initialized the official Pose Landmarker Lite model, probed available cameras, and documented the reproducible setup and unresolved LaMa imports. | `scripts/check_environment.py`, pinned dependency files, README setup steps, Task 1.2 evidence, and this disclosure entry; local environments and model/source assets remain ignored. | Synthetic image/array, real camera-frame, pose-model initialization, CUDA computation, and package-consistency checks passed on the confirmed demo laptop. Fresh-environment reproduction passed. LaMa import remained unresolved at `albumentations`; no inpainting inference or human review was performed. |
| AI-006 | November 6, 2026 | OpenAI Codex assistant | Implemented the approved Task 1.3 raw fixed-camera preview, a deterministic failure/exit/coordinate check, launch and troubleshooting documentation, and the Task 1.3 evidence note. Ran local OpenCV, camera, restart, unavailable-index, and contention checks. | `scripts/preview.py`, `tests/test_preview.py`, `README.md`, `docs/PHASETASK.md`, and this disclosure entry. No footage was saved or uploaded; no dependency was added. | Camera index 0 opened with DirectShow at 640×480 in the preview. Three single-session samples measured 112 reads/11.445 s/9.79 FPS, 144 reads/14.645 s/9.83 FPS, and 335 reads/11.173 s/29.98 FPS; these varied and are not a two-person baseline. Empty-frame, `q`, window-close, KeyboardInterrupt, and asymmetric-marker checks passed. Unavailable-index and busy-camera paths returned readable failures; a second backend opened during contention but could not read. Same-value exposure setters were accepted for auto exposure/exposure; autofocus/focus were unavailable. No live-view identity selection, physical framing, movement stability, two-person run, or human review was completed. The preview handler released the camera on Ctrl+C and the same command reopened it; the PTY wrapper reported exit code 1. |
| AI-007 | November 6, 2026 | OpenAI Codex assistant (model/version not exposed) | Implemented the approved Task 1.4 local pose/mask diagnostic, deterministic checks, trial instructions, and evidence/disclosure updates. Inspected the installed MediaPipe 1.2.2 API and consulted Google's official Pose Landmarker guide, Lite bundle, model card, and SDK license. | `scripts/pose_diagnostic.py`, `tests/test_pose_diagnostic.py`, `README.md`, `docs/PHASETASK.md`, new `docs/TEST_REPORT.md`, and this disclosure entry. No dependency was added. The diagnostic was run locally with still capture disabled. | Pose initialization and all 12 unit tests passed. Three unstaged dark-view runs at 640×480 showed 1/1, 0/0, then 1/1 poses/masks, without ground-truth labels; the final fitted layout showed nine low-visibility landmarks in one snapshot. MediaPipe emitted a non-fatal NORM_RECT/image-dimensions projection warning, so coordinate accuracy remains unverified. The raw preview reopened afterward. No participant media was saved. Standing, approach, hug, separation, crossing, and bystander trials, model comparison, and human review remain pending; see `docs/TEST_REPORT.md`. |
| AI-008 | November 8, 2026 | OpenAI Codex assistant (model/version not exposed) | Implemented the approved Task 1.5 local still-image adapter and deterministic checks; acquired the Big-LaMa archive at a pinned Hugging Face revision; inspected the upstream generator integration, checkpoint metadata, and separate code/model-card license claims; updated setup, experiment, and evidence documentation. | `scripts/inpaint_experiment.py`, `scripts/check_environment.py`, `tests/test_inpaint_experiment.py`, `README.md`, `docs/PHASETASK.md`, `docs/TEST_REPORT.md`, and this entry. No package was installed. The checkpoint and source checkout are ignored local assets. | The safe `weights_only=True` loader built and placed the pinned generator on CUDA and completed one synthetic 80×64 RGB/mask inference on the RTX 4050. Four new tests and the existing checks passed. No participant media was supplied, saved, or sent to an external tool; therefore no two-person reconstruction, repeated benchmark, visual quality review, or human review is claimed. Checkpoint card terms and community-account provenance remain for human review. See `docs/TEST_REPORT.md`. |
| AI-009 | November 8, 2026 | OpenAI Codex assistant | Defined the initial hug-rule and feature contract, provisional thresholds, and private clip/event labeling convention at the user's request. | `docs/PRD.md`, `docs/TECHNICAL.md`, `docs/PHASETASK.md`, and this entry. | Definitions and illustrative arithmetic only; no detector implementation, participant recordings, calibration, real-world validation, or human review is claimed. |
| AI-010 | November 9, 2026 | OpenAI Codex assistant | Implemented the user-approved Task 2.1 plan: typed frame-aligned perception records, validation, conservative participant association, opt-in diagnostic labels, and deterministic tests. Preserved and extended the existing technical notes. | `scripts/perception.py`, `scripts/pose_diagnostic.py`, `tests/test_perception.py`, README, technical notes, phase checklist, and test report. | Automated adapter/tracking/display checks and mocked diagnostic integration were run locally. Missing test dependencies were installed in the local environment; the existing project dependency files were unchanged. CPU-only PyTorch was used for existing preprocessing tests, not GPU verification. No webcam, participant trial, calibration, human review, or live identity reliability is claimed; see the test report. |
| AI-011 | November 9, 2026 | OpenAI Codex assistant | Implemented the user-approved Task 2.2 plan: every-pair hug evidence from torso proximity, wrist/forearm geometry, and fresh same-pair movement history; opt-in diagnostic explanations; deterministic tests and documentation. | `scripts/hug_evidence.py`, `scripts/pose_diagnostic.py`, `tests/test_hug_evidence.py`, README, technical notes, phase checklist, and test report. | All 66 tests passed, including 28 new geometry/history/diagnostic checks; direct/package CLI help, compilation, and whitespace checks passed. No dependencies were added or installed in this task. Only synthetic data and mocked capture/model inputs were used. Recorded interaction comparison, calibration, human review, and live validation remain pending. No confirmation timer, pair locking, covering, or reconstruction was implemented. |
| AI-012 | November 9, 2026 | OpenAI Codex assistant | Implemented the user-approved Task 2.3 plan: timestamp-driven interaction states, single-pair selection, candidate pauses/resets, confirmed pair locking, release, monotonic interaction generations, opt-in diagnostic controls/panel, one-shot confirmation logging, tests, and documentation. | `scripts/interaction.py`, `scripts/pose_diagnostic.py`, `tests/test_interaction.py`, README, technical notes, phase checklist, and test report. | All 96 tests passed, including 30 new state/timing and synthetic/mocked integration checks; direct/package CLI help, compilation, and whitespace checks passed. No package was installed or new dependency added. No real webcam/model inference, participant footage, live calibration, or human review is claimed. Covering and reconstruction remain later tasks. |

| AI-013 | November 9, 2026 | OpenAI Codex assistant | Implemented the user-approved Task 2.4 plan: stateless selected-pair masks, independent cleanup, opaque black cover with outer feathering, non-target guards, degraded statuses, same-frame comparison/alert integration, tests, and documentation. | `scripts/cover.py`, `scripts/pose_diagnostic.py`, `tests/test_cover.py`, README, technical notes, phase checklist, and test report. | All 113 tests passed, including 17 new synthetic/mocked checks; direct/package CLI help, compilation, and whitespace checks passed. No package was installed, dependency added, webcam opened, participant media used, or reconstruction run. Coding complete; live calibration, participant trials, and human review pending. |

| AI-014 | November 9, 2026 | OpenAI Codex assistant | Implemented the user-approved Task 2.5 plan: opt-in OpenCV operator comparison/status/help, provisional sensitivity presets and synchronized controls, separate optional diagnostics, application timing, automated checks, synthetic render inspection, and documentation. | `scripts/operator_ui.py`, `scripts/pose_diagnostic.py`, `tests/test_operator_ui.py`, README, technical notes, phase checklist, and test report; ignored synthetic renders under `outputs/task25-synthetic/`. | All 129 tests passed, including 16 new operator checks; direct/package CLI help, compilation, whitespace checks, and synthetic visual inspection passed. No dependencies were added/installed, webcam opened, real model inference run, or participant media used. Native UI usability, live participant calibration, hardware measurements, and human review remain pending. |

| AI-015 | November 9, 2026 | OpenAI Codex assistant | Implemented the user-approved Task 2.6 plan: spawned asynchronous reconstruction worker with IPC bridge/bounded slots, original-frame snapshots, generation rejection, CUDA adapter validation, separate preview/status, timeout/error/reset/cleanup behavior, camera-free smoke, tests, and documentation. | `scripts/reconstruction.py`, `scripts/inpaint_experiment.py`, `scripts/operator_ui.py`, `scripts/pose_diagnostic.py`, `tests/test_reconstruction.py`, README, technical notes, phase checklist, and test report; ignored synthetic renders under `outputs/task26-synthetic/`. | All 145 tests passed, including 16 new reconstruction checks; CLI help, compilation, whitespace checks, and synthetic visual inspection passed. Real spawned-adapter smoke returned CUDA unavailable under local `torch==2.12.1+cpu`; no successful model inference, webcam, participant media, or GPU benchmark occurred. No packages were installed or dependencies added. Coding complete; local CUDA integration blocked, with demo-laptop success/live validation/human review pending. |

No autonomous sub-agents were used in these recorded tasks. Tasks 2.1–2.6 added local participant tracking, current hug-evidence calculation, timestamp-based confirmation/release, selected-participant covering, operator controls/timing, an early asynchronous reconstruction snapshot worker, and opt-in diagnostic integration. No model training, stable reconstruction cache, live reconstruction composition, or automated development of a complete application was performed. Task 1.5 included one synthetic still-image inference on the demo laptop; it does not validate participant removal or this checkout's new worker integration.

The exact underlying model/version is not independently recorded in this log. The tool was OpenAI Codex; do not add a more specific model attribution unless it can be verified.

## 3. Suggested disclosure summary for the next check-in

The team should review and update the following before submitting it:

> We used OpenAI Codex to help review our proposal and development schedule, research candidate computer-vision and inpainting tools, draft project documents, prepare Task 1.2 environment checks, implement the Task 1.3 raw preview, and build the Task 1.4 MediaPipe Pose Landmarker diagnostic. For Task 1.5, Codex implemented a local Big-LaMa still-image adapter, downloaded a pinned checkpoint, added deterministic checks, and documented the setup. One synthetic 80×64 input completed on CUDA on the RTX 4050. No consented two-person images or masks were available, so no participant reconstruction, timing comparison, quality inspection, or human review was completed. The checkpoint model card declares Apache-2.0, but the community-hosted archive has no separate license file; human terms/provenance review remains pending. The earlier `albumentations` failure concerned the original predictor path and remains historical evidence.

Only retain statements that still match reality at submission time. Add later AI coding, debugging, design, test-generation, or presentation assistance rather than reusing this paragraph unchanged.

## 4. Human responsibilities and use boundaries

The team remains responsible for:

- Choosing the scope and approving or rejecting AI recommendations.
- Understanding every accepted algorithm, dependency, and generated code change.
- Implementing substantial project work and documenting each member's contribution.
- Reviewing exact code/model licenses and artifact provenance.
- Collecting consented test data and calibrating the hardware and thresholds.
- Running experiments, interpreting failures, and reporting actual measurements.
- Reviewing AI-generated tests for whether they test useful behavior.
- Explaining the architecture, limitations, and implementation during Q&A.
- Completing check-ins and the final audit according to organizer instructions.

Bounded AI assistance may include explaining an API, comparing documented approaches, suggesting an isolated fix, reviewing a human-written change, drafting a small test, or editing documentation. Record what was accepted, changed, and verified.

Do not use AI to fabricate benchmarks, conceal authorship, invent completed human reviews, or substitute an autonomous end-to-end build for the team's engineering. Do not claim a percentage of AI contribution without a clear, defensible basis; describe concrete tasks and artifacts instead.

Do not send participant footage, credentials, private repository content, or other sensitive material to external tools without appropriate authorization and consent. Runtime inference is planned to remain local.

## 5. Runtime AI versus development assistance

These are different disclosures:

- **Development assistance:** AI tools used to research, write, review, debug, test, or document the project. Record them in this log.
- **Runtime AI:** pretrained models executed by BitterVision to estimate poses, create masks, and reconstruct pixels. Describe them in the technical documentation and model inventory.

MediaPipe 1.2.2 and the official Pose Landmarker Lite asset were installed and initialized on the demo laptop for Task 1.2; this does not validate multi-person performance. For Task 1.5, the pinned LaMa generator source and the `smartywu/big-lama` checkpoint were loaded with the existing environment, and one synthetic inference completed on CUDA. This does not validate participant removal or hidden-scene accuracy. The model card's Apache-2.0 claim is separate from the LaMa source-code license, and the community-hosted checkpoint's terms/provenance require human review. See `docs/TEST_REPORT.md` for hashes, versions, and pending real-image evidence.

For each selected runtime model, record name/variant, source, checkpoint checksum, license reference, package versions, purpose, execution location, and measured limitations. Do not imply the team trained a pretrained model.

## 6. Continuing usage log template

Add a record for each meaningful assistance task or coherent group of related tasks. A tiny autocomplete does not need a separate essay, but substantive generated code and autonomous activity must not disappear into an unexplained catch-all entry.

```text
Entry ID:
Date and timezone:
Human requester / responsible team member:
AI tool and verified model/version, if known:
Purpose / request summary:
Inputs shared, including any private material:
Assistance received:
Affected files, commit, or document:
What the human accepted, changed, or rejected:
Human reviewer and review date:
Checks or experiments actually performed:
Results and known limitations:
Evidence location:
```

Keep records concise and link to real commits, reports, or consented recordings where useful. Do not invent missing prompts or exact token/code percentages. Label reconstructed historical summaries as summaries rather than verbatim transcripts.

## 7. Human review register

| Artifact or decision | Human reviewer | Review date | Changes/decision | Evidence |
| --- | --- | --- | --- | --- |
| PRD version 0.1 | Pending | Pending | Not yet approved | Pending |
| Phase-task execution plan | Pending | Pending | Timeline-aligned planning draft; implementation tasks not completed | Pending |
| Task 1.2 environment setup and evidence | Pending | Pending | Local synthetic, camera, pose, CUDA, dependency, and fresh-environment checks recorded; teammate reproduction and human review remain pending | `docs/PHASETASK.md`, `README.md` |
| Task 1.3 preview implementation and physical baseline | Pending | Pending | Preview code and local checks recorded; camera identity selection, framing, two-person baseline, visual exposure/focus behavior, and human review remain pending | `scripts/preview.py`, `README.md`, `docs/PHASETASK.md` |
| Task 1.4 pose/mask diagnostic and interaction evidence | Pending | Pending | Software path and deterministic checks recorded; staged pose/mask scenarios, conditional model comparison, and human review remain pending | `scripts/pose_diagnostic.py`, `docs/TEST_REPORT.md`, `docs/PHASETASK.md` |
| Task 1.5 adapter, synthetic check, and model terms | Pending | Pending | Synthetic CUDA integration and local checks recorded; two-person results and checkpoint terms/provenance review remain pending | `scripts/inpaint_experiment.py`, `README.md`, `docs/TEST_REPORT.md` |
| Task 2.1 perception/tracking and diagnostic integration | Pending | Pending | Coding and deterministic/mocked checks recorded; live crossing, occlusion, bystander trials, calibration, and human review remain pending | `scripts/perception.py`, `tests/test_perception.py`, `docs/TEST_REPORT.md` |
| Task 2.2 hug evidence and diagnostic integration | Pending | Pending | Coding and automated checks recorded; real-clip comparison, false-positive analysis, calibration, and human review remain pending | `scripts/hug_evidence.py`, `tests/test_hug_evidence.py`, `docs/TEST_REPORT.md` |
| Task 2.3 interaction state machine and diagnostic controls | Pending | Pending | Coding and automated timing/pipeline checks recorded; all timing defaults remain provisional, with live calibration and human review pending | `scripts/interaction.py`, `tests/test_interaction.py`, `docs/TEST_REPORT.md` |
| Task 2.4 selected-participant cover and diagnostic comparison | Pending | Pending | Coding and synthetic/mocked checks recorded; morphology calibration, live clothing/edge/motion/bystander trials, and human review pending | `scripts/cover.py`, `tests/test_cover.py`, `docs/TEST_REPORT.md` |
| Task 2.5 operator interface, sensitivity controls, and application timing | Pending | Pending | Coding, synthetic/mocked checks, and array-render inspection recorded; native UI usability, live calibration, hardware latency, and teammate review pending | `scripts/operator_ui.py`, `tests/test_operator_ui.py`, `docs/TEST_REPORT.md` |
| Task 2.6 asynchronous reconstruction worker and snapshot preview | Pending | Pending | Coding and synthetic/spawned/mocked checks recorded; real smoke blocked on local CUDA absence; demo-laptop GPU success, live responsiveness/quality, and human review pending | `scripts/reconstruction.py`, `tests/test_reconstruction.py`, `docs/TEST_REPORT.md` |
| MediaPipe/LaMa baseline selection | Pending | Pending | Candidate checkpoint/integration selected; product baseline and checkpoint terms review remain pending | `docs/TEST_REPORT.md`, `docs/PHASETASK.md` |
| Hardware performance targets | Pending | Pending | Unmeasured proposed targets | Pending |
| This disclosure and completeness across the team | Pending | Pending | Team members must add other usage | Pending |

Replace pending fields only after the corresponding work occurs. AI document checks are not a substitute for the human-review entries above.

## 8. Check-ins and final audit

| Milestone | Due | Disclosure work |
| --- | --- | --- |
| Check-in 1 | November 8, 2026, 6:30 PM PHT | Review this initial record; add setup, model-selection, and feasibility assistance. |
| Check-in 2 | November 15, 2026, 6:30 PM PHT | Add actual detection, tracking, mask, UI, and integration assistance with human verification. |
| Check-in 3 | November 22, 2026, 6:30 PM PHT | Add reconstruction, optimization, testing, and limitation-analysis assistance. |
| Final audit | November 27, 2026; exact audit cutoff to clarify | Consolidate all members' usage and follow the organizer's required format. |

The final ZIP deadline is November 27 at 8:30 PM PHT. The supplied audit/check-in wording also mentions 6:30 PM, so prepare the audit by 6:30 PM until organizers clarify the final-audit cutoff. Do not assume this working Markdown file alone satisfies the final audit.

Before submission, confirm:

- Every team member has added relevant AI usage, including other chats and tools.
- Actual coding, debugging, testing, and presentation assistance is included.
- Claims of human review and measurements have evidence.
- Runtime pretrained models and third-party work are attributed separately.
- The disclosure describes the final tagged version and identifies any earlier discarded AI suggestions that materially affected decisions.
- The team can explain accepted implementation choices without relying on the assistant.
- Organizer-specific audit questions and formatting are completed.

## 9. Limits of this record

This document is based on the observed planning and documentation work, not a complete independent audit of team activity. Repository permissions, organizer submissions, other AI sessions, and future development have not been verified. The team must update and review it before presenting it as its disclosure.

## Task 3.1 assistance — November 15, 2026

AI assisted reconstruction contract implementation, tests, CUDA verification, and documentation. Human review, live participant evaluation, and checkpoint terms review remain pending. No participant media was used in the synthetic verification.

## Task 3.2 assistance — November 15, 2026

AI assisted cache design, implementation, synthetic tests, and documentation. Human review, live participant evaluation, and CUDA execution for this change remain pending. No participant media was used in the synthetic verification.

### Task 3.4 investigation — November 15, 2026

OpenAI Codex inspected the reconstruction and cover paths, ran software checks,
and documented the pending calibration. No algorithm or setting was changed, and
no participant footage was captured, processed, or uploaded. Real-scene quality
and human review remain pending; see `docs/TEST_REPORT.md`.

## Task 3.3 assistance — November 15, 2026

AI assisted the approved live composition and scheduling changes, synthetic checks, real CUDA checks, and documentation. No participant media was used. Live participant evaluation, expanded freshness/status tests, calibration, and human review remain pending.

## Tasks 3.1 and 3.2 completion/debug assistance — November 16, 2026 (PHT)

OpenAI Codex implemented the approved environment-reproduction and cache-audit plan. Assistance included dependency/import inspection, extending the two-file runtime pin set, installing a fresh local CUDA environment, verifying source revision and checkpoint hashes, reproducing and fixing pending snapshot freshness when masks stay unchanged, and adding/correcting cache regressions. Affected artifacts are `requirements.txt`, `scripts/reconstruction.py`, `tests/test_reconstruction.py`, README, phase checklist, technical notes, and test report.

Verification used synthetic arrays and mocked inputs, plus real local CUDA adapter, spawned-worker, and controller/cache inference. The full suite passed 160 tests. No participant footage was captured, used, saved, or uploaded. No sub-agents were used. Human review, participant evaluation, and checkpoint terms review remain pending. Commands, environment details, measured samples, and the limitations are recorded in the November 16 test report.

## Task 3.3 asynchronous perception assistance — November 16, 2026 (PHT)

OpenAI Codex implemented the approved bounded perception worker and source-aligned reconstruction-mode display integration. Assistance covered worker lifecycle and invalidation, responsive controls, scene generations, frame/order/age rejection, honest processed-frame counters and scenario intervals, regression checks, and technical/setup documentation. Affected artifacts are `scripts/perception_worker.py`, `scripts/pose_diagnostic.py`, `scripts/reconstruction.py`, the perception-worker and reconstruction tests, README, phase checklist, technical notes, and test report.

Synthetic tests and real local MediaPipe/CUDA checks passed. No participant media was used or saved during those software checks, and no sub-agents were used. At the user's direction, the local camera diagnostic then ran with saving disabled. It processed 778 frames and exited cleanly, with no logged confirmation or reconstruction request. The operator ended live testing before scenario observations were supplied. Only console text was inspected; no participant images or video were saved or sent to an external tool. Participant-scenario completion, human review, and calibration remain pending. Detailed observations and limits are in the November 16 Task 3.3 report.

## Task 3.4 boundary and calibration assistance — November 16, 2026 (PHT)

OpenAI Codex implemented the approved protected-feather reconstruction change, alpha validation, configurable dilation/feather parameters, and explicit local capture/replay/review tooling. Assistance included versioned PNG/float32 NPZ recording, production-controller replay, cached/per-frame comparisons, memory/timing/provenance reporting, local review controls, regression checks, and project documentation. Affected artifacts include the new calibration script/tests, reconstruction and diagnostic code/tests, README, phase checklist, technical notes, and test report.

The final full 180-test suite passed. A real CUDA comparison used three identical synthetic sources and verified one cached request against three per-frame requests. The operator chose new participant recording and local-only visual review; a calibration preview was opened with saving gated by c. The preview was closed before recording, exposing a native-window cleanup exception that was fixed with a regression. The user then explicitly deferred participant recording. No participant media was saved, inspected by the assistant, or sent to an external tool. No sub-agents were used. Calibration, visual fidelity, human review, and the conditional transition decision remain pending; see the Task 3.4 report.

## Task 3.5 recovery and Task 3.4 code-audit assistance — November 16, 2026 (PHT)

OpenAI Codex implemented the approved manual camera recovery, scene invalidation, explicit inference retry, confirmed-exit process teardown, error latching, operator help, and regression checks. Task 3.4 auditing found and fixed deadline enforcement that could submit work after expiry. Affected artifacts include reconstruction/perception workers, diagnostic/operator code, the shared lifecycle helper, calibration code, associated tests, README, phase checklist, technical notes, and this report.

Verification passed 190 tests and real local CUDA checks for obsolete results, reset, resident serialization, confirmed shutdown, fresh-worker restart, and cached/per-frame replay. Scene/camera outcomes were synthetic or mocked and memory exhaustion was injected. No camera was opened, no participant images were processed or saved, and no sub-agents were used in this task. Only a synthetic operator render was visually inspected. Physical scene/camera trials, participant calibration, and human review remain pending. Commands, results, timing samples, test-wait adjustment, and limitations are recorded in the Task 3.5 test report.

## Task 3.6 measurements and Task 3.5 audit — November 17, 2026 (PHT)

OpenAI Codex implemented the approved numeric telemetry and software benchmark
workflow, worker/counter instrumentation, bounded GPU sample retention,
resolution comparisons, ten-minute soak, isolated precision compatibility probe,
regressions, and documentation. The Task 3.5 audit also fixed active-job metadata
remaining after confirmed teardown and added a quarantined-process recovery
regression. The user selected software fixtures, a ten-minute soak, and deferred
recording/physical validation.

Verification uses constructed images/poses/masks, real local MediaPipe on a
synthetic control, real spawned CUDA reconstruction, and native OpenCV submission
windows. Controlled observations bypass actual pose estimation and do not
establish participant quality or representative end-to-end targets. No camera
was opened, participant media processed/saved/uploaded, or sub-agents used.
Production model precision/resolution and boundary defaults remain unchanged.
Actual counts, timing samples, failed compatibility checks, fault-injection
correction, and completion limits are recorded in the Task 3.6 test report.
Participant calibration, representative performance, and human review remain
pending. No team approval or target revision is fabricated.

## Task 3.7 and Task 3.6 audit assistance — November 17, 2026 (PHT)

OpenAI Codex implemented normal-detector integrated validation, bounded private
recording, operator-only local review/annotation, split-specific event reports,
settings/runtime freezes, benchmark milestone checks, duration-boundary recovery
handling, tests, and a Check-in 3 draft. The user selected a full two-session
feasibility trial with three people, tuning fixes followed by new evaluation,
and local media retention until manual team deletion.

Software checks use synthetic images and observations, including real local CUDA
reconstruction and headless submission. They do not establish participant quality.
Participant readiness/consent is confirmed separately before camera launch;
operator review supplies visual conclusions. No participant media has been used
or uploaded during software implementation, and no sub-agents were used.
Actual trial outcomes, human review and submission must be appended when they
occur. No automatic commit or external check-in message is authorized or claimed.

## Repository review, Check-in 2 draft, and discarded duplicate cache — November 14–17, 2026 (PHT)

Claude Code (Anthropic), at one team member's request, reviewed the repository
and phase checklist on a development PC whose checkout was still at `54ac03e`,
and drafted `docs/checkins/2026-11-15-checkin-2.md` from the evidence recorded
at that commit. It also installed Python 3.12.10 with a CPU-only test
environment on that PC and wrote a separate background cache/compositing
implementation (161 local tests passed). That code duplicated the team's own
Tasks 3.1–3.3 work already pushed on November 15–16, so it was **not merged**;
it remains only on the local branch `backup/claude-cache-2026-11-16`. The
check-in draft is marked as a superseded snapshot. No camera, GPU inference,
participant media, or sub-agents were used. Human review of the draft pending.

## Two-person tracking visibility — November 24, 2026 (PHT)

Claude Code (Anthropic, Opus 5.5), at one team member's request and after their
approval of a written plan, replayed a private operator recording locally
(screen-crop replay; frames stayed in a temporary local folder and were deleted;
nothing was uploaded or committed), downloaded the official Full pose model into
ignored `.models/` for a data-gated comparison (not adopted), and changed
`scripts/pose_diagnostic.py` (identity-stable skeleton colors and labels,
explained torso rejection) and `scripts/operator_ui.py` (pair / partner-lost /
one-participant status wording), with tests in `tests/test_perception.py` and
`tests/test_operator_ui.py`. Results are in the November 24 section of
`docs/TEST_REPORT.md`. No hug thresholds were changed, no live camera trial was
run, no sub-agents were used, and commits/pushes were made only when the team
member asked. Human review pending.
At the team member's request it then added a masked second detection pass
(`SecondPassLandmarker` in `scripts/pose_diagnostic.py`, tests in
`tests/test_pose_diagnostic.py`), measured on the same local replay; an
every-other-frame variant was measured and rejected. It then added clothing-color
identity to `scripts/perception.py` (with `scripts/perception_worker.py` and
`scripts/pose_diagnostic.py` passing the source frame; tests in
`tests/test_perception.py`), and compared torchvision Keypoint R-CNN on the same
replay (weights downloaded to the local torch cache; not adopted). Finally, at
the team member's request, it revised the hug rule (`scripts/hug_evidence.py`,
`scripts/interaction.py`, tracker identity during contact in
`scripts/perception.py`, evidence panel in `scripts/pose_diagnostic.py`).
It updated the affected tests and `docs/TECHNICAL.md`, and chose provisional
thresholds by eye-labeling intervals of the same local recording.

On November 24, at the team member's request and after approval of a plan, OpenAI Codex
modified the live hug timing, contact and arm thresholds and added a bounded single-outline
hold, cover and reconstruction behavior for a possibly merged confirmed pair. It added
automated tests, replayed the existing private recording locally and produced an offline
comparison video; footage was not uploaded or committed. The hold is heuristic and can
cover an incomplete outline or remain active after separation. Live testing and human
review remain pending.

At the team member's subsequent request, OpenAI Codex added a padded pair envelope
and a bounded empty-detection hold to the live cover and reconstruction pipeline,
with automated tests and an offline replay of the same local private recording.
The resulting estimate is partial and may hide background or miss body parts. It
has not been validated in a live participant trial.


On November 26, at the team member’s request, OpenAI Codex made reconstruction snapshot inspection opt-in, added an inspector control for OpenCV and Qt, and performed a local crop-guided partner-recovery experiment. The experiment was not adopted because identity, duplicate and bystander validation remained incomplete. Footage and inspection images stayed local. Live camera testing and human review remain pending.


In a November 26 follow-up, OpenAI Codex added provisional rejection of the raised-arm fallback for extreme apparent pair-scale differences and separate detector-pass telemetry after testing local recordings. The scale rule can miss valid interactions between differently sized people. Guided partner recovery and smaller inference input were evaluated but not adopted; sustained tracking and live performance remain unverified.


In the subsequent November 26 follow-up, OpenAI Codex added a current-frame, appearance-guided partner crop and a weak-contact release rule. The guided detector improved one local held-hug replay but reduced first-hug coverage on the November 24 regression and increased measured offline engine time. The search hint is not facial identity or a substitute for current image evidence; live and crossing-bystander testing remain open.


On November 26, at the team member's request, Anthropic Claude (Claude Code) reviewed the previous commit against local replays, changed the cover hold so a lone blended outline that the interaction rules already bounded to the pair keeps the cover even when the tracker gives it a new ID, kept an open reconstruction inspector across interactions instead of recreating it, and made camera opening try Media Foundation before DirectShow after measuring 30 versus 10 frames per second on the test camera. Two partner-recovery adjustments were tried and not adopted because replay quality did not improve. Footage, extracted frames and metrics stayed local. Live two-person timing, bystander crossing and a consented live run remain pending.
