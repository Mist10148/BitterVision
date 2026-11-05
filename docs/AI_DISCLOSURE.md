# BitterVision — AI Assistance Disclosure and Usage Log

| Field | Value |
| --- | --- |
| Team | Team Cyfer |
| Prepared | November 6, 2026 |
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

No autonomous sub-agents were used in these recorded tasks. No application logic, model training, inpainting inference, or automated development of a complete application was performed. The environment checks do not validate the proposed live application.

The exact underlying model/version is not independently recorded in this log. The tool was OpenAI Codex; do not add a more specific model attribution unless it can be verified.

## 3. Suggested disclosure summary for the next check-in

The team should review and update the following before submitting it:

> We used OpenAI Codex to help review our proposal and development schedule, research candidate computer-vision and inpainting tools, draft project documents, prepare Task 1.2 environment checks, implement the Task 1.3 raw preview, and build a Task 1.4 MediaPipe Pose Landmarker diagnostic with deterministic checks. Three unscripted Lite runs on CPU at 640×480 showed varying pose/mask counts without ground-truth labels; the raw preview reopened after the diagnostic. This did not test a staged two-person interaction: the hug, crossing, and bystander trials, conditional Full comparison, and human review remain pending. The original LaMa inference entry point did not import because `albumentations` was not installed; no checkpoint inference was run. The team still needs to review the changes, reproduce the setup independently, and continue LaMa compatibility work under Task 1.5.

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

MediaPipe 1.2.2 and the official Pose Landmarker Lite asset were installed and initialized on the demo laptop for Task 1.2; this does not validate multi-person performance. The upstream LaMa inference source was checked for imports but remains unresolved because `albumentations` is missing from the current environment. No inpainting checkpoint was downloaded or run. If the team selects a different integration, update both the PRD and inventory with the actual choice.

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
| MediaPipe/LaMa baseline selection | Pending | Pending | Feasibility tests required | Pending |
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
