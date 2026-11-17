# BitterVision — Product Requirements Document

| Field | Value |
| --- | --- |
| Team | Team Cyfer |
| Event | PANdesal.DEV Wackathon — Phase 2: Development |
| Theme | Useless Problems. Serious Engineering. |
| Document version | 0.1 |
| Prepared | November 5, 2026 |
| Timezone | Philippine Time (PHT, UTC+8) |
| Status | AI-assisted planning draft; team review and hardware validation pending |
| Final submission | November 27, 2026, 8:30 PM PHT |
| Demo Day | November 29, 2026 |

## 1. Purpose and document status

This document turns the approved project concept, supplied development timeline, competition mechanics, and implementation research into an actionable specification. It describes the intended product, the smallest complete implementation, failure behavior, validation requirements, and submission obligations.

At the time of preparation, the inspected local repository contained a README and Git configuration, with no application implementation. No model was installed or benchmarked during this research. Recommendations below must not be presented as demonstrated capabilities.

Three kinds of information are distinguished throughout:

- **Confirmed requirement:** supplied in the proposal, timeline, or organizer mechanics.
- **Proposed decision:** the recommended implementation approach, subject to team review and feasibility testing.
- **Provisional target:** an initial value or success threshold that must be measured and calibrated on the demonstration hardware.

The organizer materials supplied by the team are the source for competition obligations. Later organizer instructions take precedence. External technical sources are listed in section 20.

## 2. Project identity and ownership

### Implemented prototype status — November 17, 2026

The current local prototype uses MediaPipe Lite poses and per-person masks,
conservative image-space tracking and timed hug evidence, immediate opaque cover,
and a spawned Big-LaMa worker at a 320-pixel long-side cap in FP32. Its
validity-tracked generated cache composes only inside the current effect support;
unreconstructed support remains covered. Previews share the exact original source
used by perception. Reset, manual camera reopen, obsolete work rejection and
explicit failure retry are implemented. See [technical notes](TECHNICAL.md).

Task 3.6's ten-minute controlled-observation soak measured 17.29 processed
updates/s and 155 ms application-age p95. It bypasses actual pose estimation and
does not establish representative full-pipeline targets or participant quality.
Accepted cold reconstructions took roughly 9–13.5 seconds in measured cases,
missing the provisional three-second target. FP16 failed model FFT compatibility;
320/FP32 and provisional 2/2 boundary radii remain unchanged.

Task 3.7 provides normal-detector recording, local human review, separate
tuning/evaluation reports and settings/runtime freezes. Participant measurements,
calibrated camera distance/angle, visual quality, independent event performance,
and the no-empty-scene live demonstration still require actual trial evidence.
The Check-in 3 document is a draft until human review and submission are recorded.
These updates describe implementation progress; provisional targets elsewhere
in this PRD remain targets. See [test evidence and limits](TEST_REPORT.md).

**Project name:** BitterVision.

**Tagline:** Because looking away was apparently too simple.

**Team members from the proposal:** Francis Gabriel Austria, Om Shanti Limpin, and Carlos John Aristoki.

**Team lead / primary contact:** Francis Gabriel Austria.

BitterVision humorously responds to sustained hug-like gestures by hiding the participating people from a camera preview. The joke is an exaggerated defense against witnessing affection; the engineering problem is interaction detection, selective masking, and temporally stable background reconstruction.

The application detects visible movement and body geometry. It does not identify romantic relationships, infer emotions, recognize faces, or decide whether people are a couple.

The team should assign a human owner to each work area before implementation:

| Work area | Owner responsibilities | Assignment |
| --- | --- | --- |
| Detection and tracking | Pose evaluation, interaction rules, identity association, false-trigger tests | Team to assign |
| Masks and reconstruction | Mask quality, LaMa feasibility, caching, blending, GPU measurements | Team to assign |
| Application and delivery | Camera/UI integration, reproducibility, test evidence, documentation, submission | Team to assign |

Ownership is not a barrier between components. All members should understand the complete pipeline and be able to explain their contributions.

## 3. Product goal and success definition

The primary product goal is a local, fixed-camera prototype that detects a supported sustained hug, immediately covers the participants, and attempts to replace them with a stable AI-generated background without requiring an empty-scene capture first.

The intended experience is:

1. The operator opens the application and sees original and filtered previews.
2. The operator enables Single Defense Mode.
3. Two consenting participants enter the supported camera area.
4. Ordinary movements do not automatically trigger removal.
5. A sustained hug-like interaction is confirmed after the configured duration.
6. The application displays **EMOTIONAL THREAT DETECTED** and covers the participants.
7. Background reconstruction runs while the preview remains responsive.
8. When usable reconstruction is available, the cover transitions to the generated background and the application may display **PEACE RESTORED**.
9. The effect follows the selected participants while the interaction remains active, then releases after separation or an explicit reset.

Stable AI background replacement is the main engineering goal. A reliable cover is an essential intermediate milestone and operational fallback, but covering alone does not demonstrate completion of that goal. Seamless real-time removal and additional gestures are stretch goals.

## 4. Users and operating conditions

### 4.1 Users

- **Operator:** starts the camera, enables the effect, adjusts sensitivity, resets the background, and explains the demo.
- **Participants:** consenting people performing supported and ordinary interactions in view of the camera.
- **Judges/viewers:** compare the original and filtered feeds and inspect measured behavior and limitations.

### 4.2 Initial supported conditions

- One fixed webcam; no deliberate camera movement during an active effect.
- RTX 4050 laptop with 6 GB VRAM as specified in the proposal.
- Stable indoor lighting and a mostly static background.
- One active interacting pair at a time.
- Both participants sufficiently visible for the selected pose model; framing should include the full body where practical.
- A documented camera distance and angle established through calibration.
- Local inference after required model files have been downloaded.

The camera must be securely mounted. Exposure and focus should be kept stable where the camera allows it. Exact capture resolution, processing resolution, and framing distance are outcomes of hardware testing rather than assumptions about the laptop.

A third person entering the scene is a required robustness test. Reliable arbitrary crowd interactions are outside the first prototype's scope. Where a bystander and a target cannot be distinguished, the application must expose uncertainty rather than confidently remove the wrong person.

## 5. Scope

### 5.1 Required first implementation

- Webcam capture and side-by-side original/filtered views.
- Multiple-person pose estimation and confidence handling.
- A sustained hug-like gesture detector using evidence over time.
- Short-lived participant identities across successive frames.
- Masks for the selected participants and immediate visual covering.
- Asynchronous AI image inpainting and reuse of valid reconstructed areas.
- Original scene pixels retained outside the effect mask.
- Explicit behavior for missing poses, ambiguous tracking, unavailable models, failed reconstruction, and stale results.
- Single Defense Mode, sensitivity control, reset, exit, and visible status.
- Measurements, repeatable test clips, documentation, model provenance, and AI-use disclosure.

### 5.2 Stretch goals

- Removal that appears seamless at the preview frame rate.
- Better handling of moving backgrounds, difficult occlusions, or larger participant motion.
- Additional gesture types after sustained-hug behavior is reliable.
- Improved video reconstruction, if the base pipeline leaves time and hardware capacity.

### 5.3 Explicit exclusions

Do not build accounts, a backend service, cloud video storage, a mobile application, facial recognition, emotion classification, relationship inference, custom foundation-model training, or a general-purpose video editor. A moving camera and multiple simultaneous interacting pairs are not first-version requirements.

Do not introduce a pre-recorded empty background as a hidden replacement for the proposed AI reconstruction. Any prerecorded backup demo must be clearly identified as a recording.

## 6. Technology decisions and feasibility gates

### 6.1 Recommended baseline

| Component | Proposed choice | Responsibility and qualification |
| --- | --- | --- |
| Application language | Python | One local application; select a version supported by all chosen runtime packages and pin it after the installation test. |
| Video and image processing | OpenCV and NumPy | Camera capture, frame transforms, overlays, morphology, blending, and initial preview controls. |
| Pose and initial masks | MediaPipe Pose Landmarker Tasks API | Multiple poses, landmarks, confidence values, and optional segmentation masks. Validate overlap behavior before accepting it. |
| Initial pose execution | CPU baseline | Reserve GPU capacity for inpainting; measure CPU throughput. Do not assume the Python package uses CUDA. |
| Interaction detector | Explicit temporal rules | Explainable proximity, arm geometry, confidence, persistence, and release rules. |
| Initial participant association | Position, size, and motion matching | Small bounded problem; reject ambiguous matches instead of relying on result-list order. |
| Inpainting | Pretrained LaMa / Big-LaMa candidate | Image-plus-mask inference; no training required. Installation, weights, license terms, memory, and quality need verification. |
| GPU execution for inpainting | PyTorch with a compatible CUDA build | Test on the actual laptop and record driver/runtime/package versions. |
| First interface | OpenCV previews, text, keyboard shortcuts, and a sensitivity trackbar | Keep UI implementation small until the processing pipeline works. |
| Source and documentation | Private Git repository and Markdown | Human-owned changes, experiment records, source references, final reproducible version. |

MediaPipe's Tasks API supports `num_poses` and `output_segmentation_masks`; its default pose count is one. Begin with capacity for the interacting pair and a bystander, then measure the effect on performance. Its documented result has pose arrays and masks, not an application-level persistent identity contract. [S1, S2]

Begin with the smallest official Pose Landmarker model variant that passes the team's recordings. Compare a larger variant only when errors justify the added cost. The decision should depend on hug-time occlusion and mask quality, not only generic model accuracy.

LaMa is an image-inpainting model designed for large masks. It does not itself provide a persistent video background or participant tracking; those are responsibilities of BitterVision. The original repository uses an older software environment. Avoid copying its complete training dependency list into the application without proving compatibility. Prefer a reproducible inference-only integration whose provenance is recorded. [S3, S4]

### 6.2 Gate A: pose, masks, and identity

Run the baseline on real recordings of approaching, hugging, separating, and crossing paths. Inspect whether both people remain detectable, whether masks cover their visible bodies, and whether association stays stable.

If the baseline repeatedly loses a participant during supported hugs, evaluate a small YOLO pose model, person instance segmentation, and ByteTrack as a bounded alternative. Ultralytics supports tracking for pose and segmentation tasks. Separate pose and segmentation outputs require geometric association; independently generated track IDs must not be assumed to agree. [S6, S7]

Before adopting that alternative, review the exact model/code licenses and the implications for project sharing. Ultralytics offers AGPL-3.0 and enterprise licensing; this document does not establish that a particular distribution arrangement complies. Do not assume that a private repository alone resolves license obligations. [S8]

### 6.3 Gate B: inpainting on the laptop

Before November 8, attempt reconstruction of an actual frame with a two-person-sized mask. Start with modest processing sizes, such as 320×240 and a larger comparison near 512 pixels on the long side, preserving aspect ratio and model-required padding.

Measure warm-up separately from repeated inference. Record peak VRAM, end-to-end elapsed time, mask size, output quality, and failures. Begin with known-correct precision. Reduced precision is an optimization to validate, not a blanket assumption that every model operation supports it correctly.

Do not select a model solely because it fits into VRAM. A blurry, implausible, or inconsistent background may fail the actual product goal despite fitting in memory.

### 6.4 Why ProPainter is not the baseline

ProPainter is a possible video-inpainting experiment. Its published estimated memory requirements for 50 frames with FP16 are approximately 2 GB at 320×240, 6 GB at 640×480, and 19 GB at 1280×720. Those estimates are not measurements of BitterVision and do not include its other workloads. [S5]

The 640×480 estimate consumes approximately the stated total VRAM capacity. Lower resolution, fewer frames, and reduced reference settings can reduce usage, but fitting does not establish live throughput. Keep ProPainter outside the critical implementation path unless a measured comparison demonstrates a clear benefit.

### 6.5 Model and dependency provenance

For every selected model, record its name, variant, source URL, exact checkpoint/version, local checksum, preprocessing, license source, runtime versions, and test results. LaMa's repository code is Apache-2.0; separately inspect the chosen checkpoint and any wrapper rather than assuming every artifact has identical terms. [S9]

Download models before the demonstration, verify a cold offline start, and avoid runtime downloads. Do not commit large model files, private recordings, secrets, or generated environments accidentally. Supply reproducible acquisition instructions and permitted supporting artifacts instead.

## 7. Functional requirements

| ID | Requirement | Acceptance evidence |
| --- | --- | --- |
| FR-01 | Open the configured camera and display original and filtered views. | Both views update; missing-camera failure has a readable message. |
| FR-02 | Allow Single Defense Mode to be enabled and disabled. | Disabling removes the effect, resets interaction state, and prevents late jobs from restoring it. |
| FR-03 | Detect and display at least two people in the supported setup. | Annotated recordings show both participants before and during supported interactions, with failures documented. |
| FR-04 | Confirm a hug-like gesture using confidence, geometry, and elapsed time. | Positive and negative recordings produce logged state transitions. |
| FR-05 | Maintain selected participant identities across frames. | Crossing, short occlusion, and departure tests do not silently transfer the effect to another person. |
| FR-06 | Cover selected people as soon as confirmation is reached. | Timestamped evidence shows cover begins without waiting for inpainting. |
| FR-07 | Reconstruct masked content without a required empty-scene capture. | Start with participants already in view; demonstrate inference from the current scene. |
| FR-08 | Reuse background only where it is valid. | Movement into an unreconstructed area falls back to covering rather than copying old foreground pixels. |
| FR-09 | Preserve live content outside the selected effect. | Unrelated scene regions remain live; bystander tests are included. |
| FR-10 | Provide sensitivity and reset controls. | Operator can adjust the documented parameters and discard cached background without restarting. |
| FR-11 | Show truthful state and performance information. | UI distinguishes disabled, searching, candidate, covering, reconstructing, reconstructed, and error states. |
| FR-12 | Remain operable when reconstruction fails. | Injected model failure leaves a responsive application and clear fallback status. |
| FR-13 | Reject stale asynchronous results. | A result from before reset, mode-off, or a new interaction cannot alter the current output. |
| FR-14 | Release the effect after the interaction ends. | Separation is followed by the configured release behavior with no indefinite removal. |

## 8. End-to-end architecture

```mermaid
flowchart TD
    A[Camera frame and monotonic timestamp] --> B[Pose landmarks and masks]
    B --> C[Participant association]
    C --> D[Temporal interaction detector]
    D --> E[Selected pair and current effect mask]
    E --> F[Immediate cover]
    E --> G[Bounded reconstruction request]
    G --> H[LaMa worker]
    H --> I[Background pixels and validity mask]
    I --> J[Composite current frame]
    F --> J
    A --> J
    J --> K[Original and filtered previews]
```

### 8.1 Execution model

Use a responsive capture/display path, a perception worker, and one reconstruction worker. They may be threads initially if measurements demonstrate that this keeps the UI responsive. Do not add services or a distributed queue.

Keep at most the newest waiting perception frame and a bounded reconstruction request. Processing every old camera frame is less useful than showing recent information. Count dropped frames and result age so responsiveness is measurable.

Each asynchronous item carries a frame identifier, monotonic capture timestamp, scene generation, interaction generation, and relevant mask/coordinate metadata. A reset, camera reopen, or camera-coordinate change increments the scene generation. A new interaction or disabling the effect invalidates prior interaction work.

Changing a flag may not cancel GPU computation immediately. Even when a job must finish, its result must be rejected if its generation is obsolete.

### 8.2 Coordinate and color handling

Record the transform between capture coordinates, inference coordinates, and displayed coordinates. Undo resizing and letterbox padding before applying masks to the original frame. Use the same mirror convention for landmarks, masks, and both previews; mirroring only the final display is the simplest approach.

Convert camera color order explicitly for model inputs and back for display. Keep binary masks, probability masks, and feathered compositing alpha conceptually distinct. Validate dimensions, dtypes, value ranges, and non-finite model outputs at component boundaries.

### 8.3 Frame alignment

Do not silently draw an old mask onto an arbitrarily newer frame. The baseline should composite a frame with its corresponding perception result and show that same source frame in the comparison view. If later optimization reuses masks on newer frames, it needs a measured maximum age and motion compensation or a fallback when alignment is unreliable.

This may make filtered preview updates slower than raw camera capture. Report both rates honestly rather than presenting repeated frames as new perception results.

### 8.4 Small internal boundaries

Keep ordinary functions or small modules for capture/UI, perception/association, interaction state, masks/compositing, and reconstruction/cache. Pass explicit frame, timestamp, track, mask, and status data between them. No plugin framework or generic model abstraction is required.

The exact file layout should follow implementation needs. A small application entry point plus focused modules and tests is sufficient; do not create empty layers simply to match a diagram.

## 9. Hug detection and tracking specification

### 9.1 Observable evidence

A candidate requires multiple compatible signals:

1. Two valid participant tracks are present.
2. Torso centers are close relative to observed body size.
3. Available arm geometry supports reaching toward or around the other torso.
4. Relative movement is compatible with an embrace rather than a brief crossing.
5. Supporting evidence persists for the configured duration.

Use shoulders and hips to estimate torso position and size; elbows and wrists contribute where sufficiently visible. Convert normalized image coordinates to a consistent pixel coordinate system before computing distances, so image aspect ratio does not distort geometry. Normalize thresholds by an appropriate torso scale to reduce sensitivity to camera distance.

This is a heuristic for a supported hug-like gesture, not a trained semantic guarantee. Similar projected poses and different depths can remain ambiguous. Document those cases.

MediaPipe world coordinates are centered on each person's hips. Subtracting separate people's world landmarks does not provide their separation in a shared room coordinate system. Use image-space evidence initially. [S2]

The initial rule targets two visible people in a fixed-camera view. It combines body proximity, arm position, movement, and sustained evidence; the initial timing and thresholds are provisional. The detailed feature definitions and examples are in [the technical notes](TECHNICAL.md).

### 9.2 Missing and uncertain evidence

- Reject invalid tracks and low-confidence joints as positive evidence.
- Missing wrist evidence must not automatically mean an arm is wrapping around someone.
- A short missing-evidence interval may pause candidate accumulation; it must not add unobserved time as positive evidence.
- A longer gap or ambiguous participant match resets the candidate.
- Both the tolerated gap and confidence thresholds require calibration with real hug recordings.

### 9.3 State machine

| State | Entry condition | Behavior | Exit condition |
| --- | --- | --- | --- |
| DISABLED | Mode off | Display unmodified feed; no interaction work accepted | Operator enables mode |
| IDLE | Mode on, no supported interaction | Search and track | Valid pair evidence starts |
| CANDIDATE | Pair has supporting evidence | Accumulate qualifying elapsed time; show progress | Confirm, lose evidence, or lose identity |
| CONFIRMED | Persistence threshold satisfied | Lock pair, cover immediately, request reconstruction | Separation, prolonged tracking loss, reset, or mode off |
| RELEASING | Evidence of separation or loss beyond short tolerance | Apply a bounded release delay; expose uncertain tracking if applicable | Resume same valid pair or return to idle |

Rendering status is separate from interaction state. A confirmed interaction may be covered, reconstructing, or reconstructed without changing its identity.

Use **1.5 seconds** as an initial candidate duration for experiments only. Define release delay and brief-gap tolerance during calibration. Use timestamps rather than a fixed number of frames, and bound contribution from intervals containing dropped or missing observations.

Sensitivity should adjust a small documented set of thresholds. It must not bypass basic visibility checks or turn proximity alone into hug confirmation. The chosen defaults and supported range belong in the final technical documentation.

### 9.4 Identity association

Match new observations to previous tracks using torso position, body scale, and plausible movement. Enforce one-to-one matches and gate implausible jumps. Never identify a person by the order in which a model returns detections.

Assign a pair identity when a candidate begins. Do not combine evidence from different pairs into one timer. After confirmation, short within-pair identity swaps may not change the combined mask, but a bystander must not silently become part of the pair.

On ambiguous tracking, avoid speculative masking of unrelated people. Permit only a short, calibrated hold of trusted target state; then release or show tracking lost. The prototype must not claim to preserve an unrelated person whose visible pixels cannot be separated reliably.

## 10. Masking and visual covering

Combine the visible masks of the confirmed pair. Remove small isolated noise, fill small holes, and slightly dilate the mask to include uncertain clothing and body edges. Calibrate these operations at the actual processing resolution.

Use an opaque interior for the immediate cover. Feather only the outer boundary so smoothing does not reveal the participants through a translucent body region. A rectangular cover is acceptable as an early fallback when target identity is known but a usable silhouette is unavailable; label it as degraded behavior and avoid expanding over bystanders indiscriminately.

Do not accumulate person masks indefinitely. A permanently growing union would erase areas where the participants no longer stand. Keep historical reconstruction validity separate from the current effect mask.

Do not blindly average masks across moving frames: this can create trails. Any temporal smoothing must be conservative and tested during walking and separation.

Generated content must not overwrite visible non-target people. If masks overlap ambiguously, preservation cannot be guaranteed; fall back or release the affected effect and document the limitation. A person physically hidden behind the targets cannot be recovered faithfully from unseen pixels.

## 11. Background reconstruction and cache

### 11.1 First reconstruction

When an interaction is confirmed:

1. Snapshot an original frame, target mask, and current generation identifiers.
2. Prepare a model input at the selected resolution, preserving sufficient surrounding context.
3. Inpaint the expanded target region.
4. Validate output shape, numeric values, and generation identifiers.
5. Store reconstructed pixels and a validity mask identifying the region for which they were generated.
6. Blend available reconstruction into the current target mask; keep covering where reconstruction is unavailable.

Do not freeze and reuse the entire original frame as a clean background. Pixels outside the generated region may contain participants or other moving objects.

### 11.2 Per-frame composition

Maintain three distinct concepts:

- **Current target mask:** where the selected participants are visible now.
- **Valid background region:** where usable cached reconstruction or accepted background observations exist.
- **Fallback region:** current target pixels without valid replacement.

For each displayed frame, use reconstruction only where the current target mask intersects the valid background region. Use the visual cover in the fallback region. Everywhere else, retain the current camera frame.

If the participants move into unreconstructed space, queue a new request covering that space with enough surrounding context. Do not launch an inpainting job for every camera frame. Allow one active job and retain only the newest useful pending work.

### 11.3 Temporal stability

Reusing generated pixels at fixed image coordinates should reduce the flicker caused by independently regenerating each frame. This is the proposed engineering approach, not an established benchmark result.

Retain already accepted background where possible when expanding the reconstructed region. A short transition between valid results may soften visible changes, but repeated blending must not smear moving foreground or hide fundamental reconstruction failures.

Naturally revealed background can improve the cache later. Accept it only when the area is confidently background across observations; exclude all detected people and moving foreground. Do not learn a stationary participant into the background simply because motion stopped. This enhancement follows the basic generated-cache implementation, rather than blocking it.

### 11.4 Invalidation and limitations

Reset the cache when the camera is reopened, capture dimensions change, the operator requests reset, or camera movement is detected. For the first prototype, manual reset after any physical camera adjustment is mandatory. Automatic motion detection may be added if it is reliable within scope.

Large lighting changes, moving screens, fans, changing shadows, reflective surfaces, and moving objects behind the pair can make cached pixels stale. The first demo uses a mostly static scene. Do not describe a frozen reconstruction as faithful preservation of a dynamic background.

### 11.5 Reconstruction failure

On model-load failure, timeout, invalid output, or GPU memory exhaustion, retain the visual cover and show a clear reconstruction-unavailable status. Do not crash the camera loop or retry without limit. A measured lower-resolution retry may be permitted; otherwise require an explicit retry/reset.

The product makes no promise that AI reconstructs the actual hidden scene. It synthesizes plausible content from available evidence.

## 12. Interface and operator controls

Show original and filtered frames at equal scale with persistent labels. Keep the main status legible and distinguish text as well as color. Do not rely on red/green alone.

Required controls:

- Enable/disable Single Defense Mode.
- Adjust sensitivity within the tested range.
- Reset background and pending interaction/reconstruction state.
- Exit and release the camera cleanly.

Provide visible keyboard help and a keyboard alternative to the sensitivity slider. Choose non-conflicting shortcuts during implementation and record them in the README. If the initial OpenCV UI cannot support required usability, select a small desktop toolkit after the processing pipeline is validated rather than introducing a web/backend stack.

Required statuses include mode off, looking for participants, candidate interaction, emotional threat detected, reconstructing, peace restored, tracking uncertain, and reconstruction unavailable.

Only display **PEACE RESTORED** when usable reconstruction covers the intended current effect region. Partial results should remain labeled partial/reconstructing. The UI must not claim AI reconstruction when it is displaying only a solid cover.

Performance display should include perception update rate, displayed frame age or end-to-end delay, and most recent reconstruction time. Additional debug overlays may show landmarks, masks, track IDs, and candidate timing during testing, but should be optional during the presentation.

## 13. Non-functional requirements

### 13.1 Provisional performance targets

These targets are proposed for calibration, not measured claims or organizer requirements:

| Metric | Initial target | How to evaluate |
| --- | --- | --- |
| Filtered preview updates | At least 15 new processed frames/second under the supported setup | Count distinct processed frames, not repeated redraws. |
| Capture-to-filtered-display delay | p95 at or below 250 ms outside reconstruction stalls | Timestamp frames; include capture buffering and rendering delay where measurable. |
| Confirmed-event-to-cover delay | Within the next rendered update; target p95 below 100 ms | Start timing at detector confirmation, separate from the intentional hug duration. |
| First reconstruction | Target within 3 seconds at selected resolution | Record request-to-usable-result time including transfer and preprocessing. |
| Memory | No out-of-memory failure in the full pipeline | Measure total device use as well as framework allocation, with usable headroom. |
| Continuous operation | At least 10 minutes without a crash or growing backlog | Include repeated interactions, reset, and mode toggling. |

If a target is missed, document measurements and tune resolution, model choice, scheduling, or scope. Do not quietly relabel an unmet target as achieved. Prioritize correct detection, responsiveness, and honest status over a high advertised frame rate.

### 13.2 Privacy and local operation

Process camera frames locally. Do not upload footage to AI services as part of the product. Do not record by default. Obtain participant consent before saving evaluation clips, limit access to the team and authorized reviewers, and document retention/deletion arrangements.

Use temporary track IDs, not facial identity. Keep personal footage and secrets out of public reports and AI prompts. Software dependencies and pretrained models must be available offline for the live demonstration.

### 13.3 Reliability and reproducibility

Pin the tested environment, document setup and model acquisition, and make camera/model errors understandable. Release the webcam and worker resources on shutdown. Keep structured measurements lightweight; a CSV or JSON experiment log is enough.

No database, telemetry service, message broker, or remote inference endpoint is needed for the initial product.

## 14. Evaluation and acceptance plan

### 14.1 Repeatable recordings

Create a small consented collection with at least 10 positive interaction events and 20 negative events as an initial feasibility set. Include multiple sessions, distances, and supported lighting conditions. This is a smoke/evaluation set, not evidence of general population accuracy.

Separate tuning and evaluation recordings by clip/session. Do not tune thresholds on every recording and then report the same collection as independent validation. Label event intervals, expected participants, and known occlusions.

Keep consented recordings and labels private, and reserve whole sessions for either tuning or evaluation. The [technical notes](TECHNICAL.md) define the initial naming and labeling format.

| Scenario | Expected behavior |
| --- | --- |
| Supported sustained hug | One confirmation after persistence threshold; cover then reconstruction attempt. |
| Very brief hug | No confirmation if shorter than the configured threshold. |
| Standing close without embracing | No confirmation from proximity alone. |
| Walking past or crossing | No confirmation; no transferred target identity. |
| Handshake, high-five, brief facing | No confirmation for the defined unsupported gestures. |
| One person alone | No pair event. |
| Third person enters | Bystander remains visible when separable; ambiguity is exposed. |
| Pair separates or one leaves | Bounded release; no indefinitely hidden participant. |
| Short arm occlusion | No invented evidence; calibrated confidence/gap behavior. |
| Movement beyond cached region | Cover new area until valid reconstruction arrives. |
| Camera or lighting changes | Reset or disclosed degraded reconstruction; no claim of stability. |
| Mode disabled during inference | Late result cannot re-enable the effect. |
| Reconstruction model fails | Preview and cover remain usable. |

### 14.2 Measurements

Report event-level precision/recall with sample counts, false triggers per minute during ordinary movement, missed supported hugs, confirmation delay, identity switches, mask leakage, and bystander corruption. Distinguish intentionally unsupported gestures from supported cases that fail.

For reconstruction, retain representative examples showing quality, latency, and limitations. Compare independent per-frame generation with cached generation on the same clip where practical. Measure temporal change only in comparable static regions; real scene movement should not automatically count as flicker.

When the true hidden background is unknown, do not claim pixel-accurate recovery. If synthetic masked images are used for quantitative comparison, identify them as a separate test with known ground truth.

An experiment record should include date, source clip, model/checkpoint, environment, input resolution, settings, warm-up count, repeated timings, memory use, observed failures, and the human conclusion.

### 14.3 Focused automated checks

Add small deterministic tests as the relevant logic is implemented:

- Candidate timing with irregular frame intervals and missing evidence.
- Evidence from different pairs cannot combine into one confirmation.
- One-to-one association and rejection of ambiguous matches.
- Reset/mode-off invalidates late results.
- Compositing preserves pixels outside the effect and does not read invalid cache regions.
- Resize/padding transforms align landmarks and masks with source frames.
- Reconstruction failure does not prevent fallback rendering.

Model quality and camera behavior still require real recorded/live tests. Unit tests alone cannot establish that hugs are detected reliably.

### 14.4 Release acceptance

The final demo version must complete the supported flow repeatedly, pass the relevant deterministic checks, survive the continuous-run test, start offline with documented assets, and have a candid report of measured quality and known failures. If stable reconstruction remains incomplete, state that directly in the submission instead of treating the fallback as equivalent completion.

## 15. Development timeline and deliverables

The dates below preserve the supplied timeline while bringing integration risk forward. The schedule is estimated and may be adjusted based on testing and organizer instructions.

| Period | Work and concrete outputs |
| --- | --- |
| November 4–8 | Private repo/access, environment, fixed-camera preview, multi-person pose/mask trials, early LaMa image test, GPU/time observations, initial gesture definition, model/license notes. Produce feasibility clips and measurements for Check-in 1. |
| November 9–15 | Temporal detection, negative-case tests, confidence calibration, participant association, masks, immediate cover, basic controls. Connect a rough reconstruction worker before the end of this period to expose integration problems. |
| November 16–22 | Cached AI reconstruction, validity handling, current-mask composition, edge refinement, fallback behavior, lighting/movement tests, memory and latency tuning. Produce an integrated demo for Check-in 3. |
| November 23–26 | Complete-flow testing, highest-impact fixes, final UI controls/status, architecture/model/limitation documentation, slides, supporting material, demo rehearsals, updated AI-use record. |
| November 27 | Final test, final AI audit, exact Git tag and full commit ID, submission ZIP review, submit by 8:30 PM PHT. |
| November 28 | Rehearse presentation, live demo, and Q&A; verify camera, lighting, power, models, and backup recording. |
| November 29 | Present and demonstrate the tagged project version. |
| November 30–December 1 | Organizer judging period. |
| December 2 | Scheduled winner announcement. |

### 15.1 Check-in evidence

- **November 8, 6:30 PM PHT:** Show camera/pose feasibility and at least an attempted inpainting benchmark; explain failures and model-selection next steps.
- **November 15, 6:30 PM PHT:** Show confirmed interactions, ordinary-action negatives, tracking, masks, immediate cover, and integration progress.
- **November 22, 6:30 PM PHT:** Show the integrated reconstruction path, cache behavior, measured latency/memory, limitations, and demonstration readiness.

Every check-in includes work completed, current challenges, next steps, and how AI tools or agents were used. Update the accompanying [AI disclosure](AI_DISCLOSURE.md) with actual activities and evidence.

## 16. Competition compliance and final submission

### 16.1 Repository and access

Maintain a private Git repository accessible to the team and designated admins only, as specified in the supplied mechanics. The named admin accounts are:

- `Gerv-G`
- `kylecdrck`
- `IvanIlagan`
- `schmayterling`

Organizers requested read-only access for those accounts. Verify effective permissions rather than assuming an invitation grants the intended role. Organization repositories have documented Read roles. This PRD does not assert that the current repository's remote access has been inspected or configured. [S10]

The supplied organizer announcements also set an earlier November 3 requirement for repository invites and the estimated timeline. Confirm the team's actual completion status in its private thread; this document is not evidence those items were submitted.

### 16.2 Human engineering and AI use

AI-assisted coding and agentic tools are allowed, but the supplied mechanics prohibit delegating the majority of development to autonomous agents and presenting the result as the team's own engineering. Team members must understand architecture, code, decisions, and implementation.

Use AI for bounded assistance, maintain honest records, and have humans implement, review, calibrate, test, and explain their work. Do not invent an AI-use percentage or claim human review before it occurs. The disclosure document records known assistance and provides a continuing log.

### 16.3 Required ZIP

The final ZIP is due **November 27, 2026, 8:30 PM PHT**. The submission form was TBA in the supplied mechanics. Include:

- Presentation slides and other presentation materials.
- Project documentation explaining implementation, architecture, models, decisions, setup, evaluation, and limitations.
- Supporting material needed to understand or demonstrate the project, subject to participant consent and artifact licenses.
- Final AI audit in the format requested by organizers.
- `FINAL_VERSION.txt` containing the actual final Git tag and full commit hash.

The supplied mechanics explicitly say an application executable is not required in the ZIP. The tag identifies the source version used for the demo.

Required version-file format:

```text
Git Tag: <actual-final-tag>
Commit ID: <full-commit-hash>
```

At release time, commit the final tested source, create and push the final tag, resolve it to its full commit hash, and place that information in the submission's version file. Generate the submission copy after selecting the commit; do not attempt to embed a commit's own hash inside that same commit. Verify the remote tag is accessible to reviewers and matches the version actually demonstrated. Do not move the submitted tag silently.

### 16.4 Timing ambiguity and resubmission

The weekly-check-in section gives 6:30 PM PHT while also listing the final audit; the final submission section explicitly gives 8:30 PM PHT and says the final audit accompanies the project. Ask organizers to clarify the final-audit cutoff in the private thread. Until clarified, plan to have the audit ready by 6:30 PM and submit the complete package before 8:30 PM.

Only one resubmission request is allowed, requires a valid reason, and is subject to facilitator approval. Do not assume post-deadline replacement is available.

## 17. Demonstration and presentation plan

The supplied format is approximately 15–20 minutes: five minutes of presentation, five–seven minutes of live demo, and five minutes of technical Q&A.

Suggested five-minute presentation:

1. Explain the absurd problem and the narrowly defined supported interaction.
2. Show the pipeline from camera to temporal detection, masks, and reconstruction.
3. Explain why immediate covering and cached inpainting were chosen for the hardware.
4. Present actual evaluation results and the most informative failure case.
5. State limitations and identify the team's engineering contributions and AI assistance.

Suggested live demo sequence:

1. Show mode off and both preview panels.
2. Enable the mode and demonstrate ordinary walking/standing without a trigger.
3. Perform a supported sustained hug and show candidate timing, alert, cover, and reconstruction.
4. Make a small tested movement to demonstrate current masks and cached background behavior.
5. Separate and show release; demonstrate reset if needed.
6. Show one bounded failure/fallback case if time permits.

Prepare a clearly labeled recording of the actual tagged version as backup. Do not present a recording as live inference or hide the delay between covering and reconstruction.

For Q&A, each member should be able to explain the gesture rules, why identity association is necessary, how invalid background pixels are avoided, why full video inpainting was not the baseline, and which performance claims were measured on the laptop.

## 18. Risks and responses

| Risk | Consequence | Planned response |
| --- | --- | --- |
| Pose failure during hugging | Missed or unstable interactions | Test overlap first; calibrate supported framing; evaluate an alternative only if needed. |
| Nearby people resemble a hug in 2D | False triggers | Require multiple cues and duration; maintain negative-case recordings. |
| Identity switch | Wrong person covered | One-to-one gated association, pair-specific timers, bounded uncertainty handling. |
| Weak person masks | Visible body fragments or erased background | Inspect silhouettes, calibrate dilation, use explicit degraded fallback. |
| Large hidden scene | Implausible inpainting | Test actual mask sizes; choose a suitable scene; disclose invented background. |
| Independent regenerations disagree | Flicker | Reuse accepted pixels and update only when needed. |
| Camera or scene changes | Misaligned/stale cache | Fixed mount, reset control, generation invalidation, documented static-scene limit. |
| GPU pressure or slow inference | Stalls or crashes | One inpainting job, bounded queues, modest input size, measured headroom, cover fallback. |
| Old research dependencies | Setup consumes development time | Prove inference early and pin a working environment. |
| Model license mismatch | Sharing/distribution issues | Record exact artifact terms before integration; do not infer from a wrapper alone. |
| AI over-delegation | Competition noncompliance and weak Q&A | Human ownership, bounded assistance, real review and experiment records. |
| Packaging/version mismatch | Demo differs from submitted reference | Verify tag, full hash, remote accessibility, and final ZIP contents. |

## 19. Outstanding decisions and next actions

The following are deliberately unresolved until evidence exists:

- Human subsystem owners and team review of this draft.
- Exact Python/package versions and working CUDA environment.
- Pose model variant and whether its masks survive the supported hugs.
- LaMa checkpoint/inference integration and artifact license review.
- Supported resolution, camera distance, lighting, and performance measurements.
- Confidence, persistence, gap, release, and mask-edge calibration.
- Whether baseline identity association is adequate or a tracker alternative is needed.
- Remote repository permissions and earlier organizer submission status.
- Final AI-audit format, audit cutoff, and submission-form URL.

The next implementation milestone is a small feasibility exercise: capture a fixed-camera clip, display multiple poses and masks, run one real masked-frame reconstruction on the laptop, and record the measurements. Use those results to confirm or revise section 6 before building the complete application.

## 20. Sources and research notes

Technical sources below were consulted during the AI-assisted research on November 5, 2026. Their descriptions support component capabilities and published estimates, not performance claims about this project. Pin exact versions during implementation because documentation and model packages can change.

| ID | Source | Use in this PRD |
| --- | --- | --- |
| S1 | [MediaPipe Pose Landmarker overview](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker) | Multi-pose configuration and optional masks. |
| S2 | [MediaPipe Python guide](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker/python) and [result API source](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/python/vision/pose_landmarker.py) | Inputs, outputs, timestamps, coordinate meanings, and result structure. |
| S3 | [Official LaMa repository](https://github.com/advimman/lama) | Large-mask image inpainting, pretrained model instructions, and original environment. |
| S4 | [LaMa requirements](https://github.com/advimman/lama/blob/main/requirements.txt) | Legacy dependency compatibility risk. |
| S5 | [ProPainter memory-efficient inference](https://github.com/sczhou/ProPainter#-memory-efficient-inference) | Published VRAM estimates and memory controls. |
| S6 | [Ultralytics tracking](https://docs.ultralytics.com/modes/track/) | Pose/segmentation tracking and ByteTrack alternative. |
| S7 | [Ultralytics pose](https://docs.ultralytics.com/tasks/pose/) and [instance segmentation](https://docs.ultralytics.com/tasks/segment/) | Alternative output types and model tasks. |
| S8 | [Ultralytics licensing](https://www.ultralytics.com/license) | Vendor licensing options; exact integration terms remain to be reviewed. |
| S9 | [LaMa repository license](https://github.com/advimman/lama/blob/main/LICENSE) | Apache-2.0 license for the repository code. |
| S10 | [GitHub organization repository roles](https://docs.github.com/en/organizations/managing-user-access-to-your-organizations-repositories/managing-repository-roles/repository-roles-for-an-organization) | Documented read-only reviewer role. |

Team-supplied primary materials:

- BitterVision Wackathon project proposal, supplied as pasted text.
- BitterVision estimated development timeline, supplied in the planning conversation.
- Wackathon Phase 2 mechanics and organizer announcements, supplied as pasted text.

These organizer materials were read as supplied; their later revisions and the team's actual submission/access status were not independently verified. Preserve the originals in the team's permitted records and update this PRD when organizer instructions change.
