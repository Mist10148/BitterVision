# Technical Notes

These definitions remain subject to calibration. Tasks 2.1–2.6 implement perception/tracking, current hug evidence, timestamp-based confirmation/release, current-frame selected-pair covering, the initial operator interface, and an early asynchronous reconstruction snapshot path. GPU success in the current checkout and stable background caching/composition remain pending.

## Task 2.1 — Perception and tracking contract

`scripts/perception.py` provides frozen typed `FrameMetadata`, `Transform`, `Landmark`, `Observation`, `PerceptionFrame`, `LostTrack`, and `TrackingResult` records, the `adapt_result(metadata, result)` MediaPipe adapter, and `ParticipantTracker(config).update(frame)` / `reset()`. No tracker library or new project dependency is used.

Frame metadata carries a sequence ID, actual monotonic application-read timestamp in seconds, source width/height, scene generation, and source-to-inference transform. Current inference is source-sized with scale `(1,1)`, zero padding, and no mirroring; nonidentity transforms are rejected until an inverse-mapping implementation exists. Display fitting happens afterward. MediaPipe's adjusted integer millisecond clock is only for inference and is not the tracking clock. Z remains MediaPipe normalized depth; X/Y are source pixels.

The adapter preserves frame-local result indices even for rejected poses. A usable pose has 33 landmarks with finite coordinates, visibility, and optional presence; confidence values must lie in `[0,1]`. Missing visibility invalidates the pose; absent presence is allowed. Finite off-image points remain unclipped for geometry. Both shoulders and hips must meet visibility >=0.5 and presence >=0.5 when present. Torso center is the mean of shoulder/hip midpoints; torso length is their distance and must be at least one source pixel. Low-confidence valid landmarks remain available for diagnostic drawing, but do not establish a torso.

Masks are copied to owned, read-only float32 source-sized probability arrays in `[0,1]`; an optional singleton channel is removed. Pose/mask count disagreement suppresses all mask attribution. An individually invalid mask does not invalidate a valid torso. Validation reasons are retained per observation. No previous-frame mask is substituted.

### Provisional association parameters

| Parameter | Default |
| --- | --- |
| Lost timeout | 0.5 seconds since last reliable observation |
| Prediction horizon | 0.2 seconds |
| Maximum predicted speed | 2 current torso lengths/second |
| Observation/previous torso-length ratio | 0.5–2.0 inclusive |
| Distance gate | `0.75 + 2 * min(elapsed_seconds, 0.2)` |
| Cost | predicted-center distance / mean torso length + `0.5 * abs(log(scale_ratio))` |
| Minimum alternative-cost margin | 0.25 for both track and observation |

`TrackerConfig` exposes these parameters. Constant velocity comes from the last two reliable observations and is speed-capped before prediction. Matching uses all pre-update tracks and requires mutually best choices with the stated margin; ties are ambiguous. Ambiguous observations receive no ID, do not update tracks, and do not allocate replacements. A valid observation outside every existing gate creates a `new` ID. Accepted associations are `matched`; invalid torso observations are `unavailable`. These statuses concern association, not model certainty or proof of a person's identity.

Lost summaries contain only ID, last-seen time, and age. They contain no old mask/landmarks for rendering or positive evidence. Tracks expire when age exceeds 0.5 seconds; re-entry then allocates a fresh ID. IDs increase across reset and scene changes within a tracker instance. Scene-generation or source-coordinate changes clear active tracks. Frame IDs and timestamps must strictly increase; invalid ordering raises `ValueError` before tracker mutation. Call `reset()` when reopening a source that restarts its sequence/clock. Reset clears the ordering baseline but not the ID counter.

The opt-in `--tracking` diagnostic renders current-frame IDs/status and validated masks; `q`, interval keys, timing, and consent-gated still capture are retained. Automated tests cover the adapter, conservative association, synthetic crossing/bystander competition, and diagnostic integration. Real interaction trials, parameter calibration, and human review remain pending. Ambiguous overlap can interrupt continuity; no appearance-based re-identification is implemented.

## Task 2.2 — Current hug-evidence contract

`scripts/hug_evidence.py` adds frozen `HugEvidenceConfig`, `CueEvidence`, `PairEvidence`, and `EvidenceResult` records, plus `HugEvidenceCalculator.update(TrackingResult)` and `reset()`. The result carries the original frame metadata, all canonical sorted track-ID pairs, per-cue values/reasons, combined statuses, contributing arm-feature identifiers, and excluded-observation reasons. Input tracking records and masks are not modified.

Only current observations with unique assigned IDs, status `new` or `matched`, 33 landmarks, and usable torso geometry participate. Torso landmarks and arm features require finite image coordinates and visibility >=0.5, plus presence >=0.5 when supplied. Missing presence is allowed. Duplicate non-null IDs or non-increasing frame IDs/timestamps raise `ValueError` before history changes. Lost summaries never supply observations. Geometry consumes the existing source-pixel X/Y values directly; Z is unused.

### Configurable defaults and interpretation

| Config field | Default | Meaning |
| --- | --- | --- |
| `visibility` | 0.5 | Minimum visibility and optional presence for torso/arm features. |
| `proximity` | 1.5 | Maximum torso-center distance divided by mean torso length. |
| `arm_distance` | 0.5 | Maximum usable wrist/forearm distance to the other torso center, divided by mean torso length. |
| `movement_window` | 0.5 seconds | Look-back interval for normalized torso-distance comparison. |
| `reference_tolerance` | 0.2 seconds | Maximum extra age of the sample at or before the look-back target. |
| `max_pair_gap` | 0.2 seconds | Maximum gap between successive valid pair observations before restarting history. |
| `max_distance_increase` | 0.25 | Maximum increase in normalized torso separation over the reference interval. |
| `contact` | 0.01 | Minimum fraction of the smaller body outline touching the other outline. |
| `contact_dilation` | 0.13 | Outline growth before the contact test, in mean torso lengths (odd pixel kernel, at least 3 px). |
| `raised_wrist` | 1.0 | A wrist at most this many own torso lengths below its own shoulders counts as an embracing arm. |

All configuration values must be finite and positive; visibility must also be <=1. Threshold comparisons are inclusive. Time comparisons use a 1e-9-second tolerance for floating-point boundary arithmetic.

For arms, inspect each person's left/right wrist and elbow against the other torso center. A usable wrist contributes its point distance; a usable elbow plus wrist contributes a clamped point-to-segment distance. A zero-length forearm is treated as its endpoint. The smallest normalized distance supplies arm evidence, with tied contributing feature labels retained. Usable features outside the threshold fail unless a usable wrist is raised (at most `raised_wrist` torso lengths below its own shoulders): arms wrapped behind a partner's back sit far from the partner's torso center but stay raised, so the cue then passes with the raised wrists as contributors. No usable features means unavailable. An unusable elbow does not discard a valid wrist.

Contact uses both participants' current segmentation masks (probability > 0.5): the first outline is dilated by `contact_dilation` × mean torso length and intersected with the second; the overlap divided by the smaller outline's area must reach `contact`. A missing, mismatched or empty mask makes contact unavailable. On the November 24 screen-crop replay, hugging pairs measured a median 0.05–0.06 and people apart, side by side or separating measured 0.00, while proximity and arm values overlapped between those groups.

Each pair stores normalized-distance samples independently. Movement uses the most recent sample at or before `timestamp - movement_window`, provided it is within `reference_tolerance` of that target. Compare current normalized distance minus the reference normalized distance, each using that frame's mean torso length. This describes projected motion, not room-space separation. Samples older than window+tolerance (0.7 seconds by default) are discarded.

A missing/ambiguous/unavailable participant removes its pair history. A `new` participant or gap over `max_pair_gap` restarts that pair's history; the current valid sample seeds a fresh window. Scene-generation or source-coordinate changes clear all history. Reset also clears the ordering baseline. Pair histories survive result reordering but never transfer to new IDs or another pair.

Combined status is `fail` if any valid cue fails (including movement), `pass` only if both participants are `matched` and proximity, arms and contact pass, otherwise `unavailable`. Movement can veto (a pair moving apart fails) but no longer blocks: during a real hug the same pair is rarely visible for 0.5 s without a break, so movement is usually unavailable. New tracks cannot immediately pass. This status is current evidence only: no candidate time, confirmed event, selected pair, cover, or reconstruction request is produced.

`--hug-evidence` enables tracking and adds a bounded explanation panel below the existing diagnostic. Its three-person model capacity yields at most three pair rows. Display fitting happens after source-aligned drawing; no inference coordinates change. Ordinary and tracking-only modes retain their prior behavior. Automated checks cover geometry/history and mocked integration; real clips, false-positive analysis, calibration, and human review remain pending.

## Task 2.3 — Timed interaction contract

`scripts/interaction.py` provides `InteractionConfig`, `InteractionState`, `ConfirmationEvent`, `InteractionResult`, and `InteractionMachine.update(tracking, evidence, *, enabled, reset=False)` / `reset()`. Results preserve frame metadata and expose state, active pair, qualifying duration, normalized progress, identity trust, reason, interaction generation, and an optional one-shot confirmation event. This module performs no rendering, masking, or reconstruction.

### Provisional, uncalibrated timing defaults

| Config field | Default | Meaning |
| --- | --- | --- |
| `confirmation_duration` | 0.8 seconds | Observed same-pair passing time required to confirm. |
| `max_observation_gap` | 0.2 seconds | Largest adjacent observation interval eligible to contribute candidate time. |
| `unavailable_tolerance` | 1.0 seconds | Maximum candidate pause (missing/ambiguous identity, unavailable cues, or a momentary arm/contact miss) or confirmed-state hold. |
| `release_delay` | 1.5 seconds | Continuous adverse-evidence time before the confirmed interaction ends. Includes the hold. |
| `blend_hold` | 8 seconds | Maximum continuous single-outline hold after a confirmed pair merges. |

November 24 values (previously 1.5 / 0.2 / 0.5 seconds) come from one screen-crop recording: hugging bodies blended into one skeleton for up to about a second, the two hugs reached 1.3 s and more than 1.5 s of observed hugging, and non-hug moments peaked at 0.4 s. They are provisional.

Durations must be finite and positive. Inclusive boundaries use a 1e-9-second floating-point tolerance. Each observed passing frame contributes its own sampling interval (the time since the previous processed frame, at most `max_observation_gap`); frames without passing evidence contribute nothing, never a fixed frame count or a longer unseen gap.

### Selection, confirmation, and release

The machine begins disabled. When enabled and idle, exactly one current passing pair with both identities reliably `matched` starts a candidate at zero time. Multiple passing pairs leave it idle with an ambiguity explanation. Current torso geometry and shoulder/hip confidence are checked independently of evidence status; lost summaries and newly assigned tracks do not establish trusted identity.

An existing candidate is retained while its own evidence passes, even if another pair also passes. Each passing observation adds its own sampling interval (<=0.2 seconds). A processed-frame gap over 0.2 seconds, the pair separating (trusted identities with failed proximity), or a pause longer than `unavailable_tolerance` invalidates the candidate. Missing/ambiguous identity, unavailable cues, and momentary arm or contact misses pause it, measured from the first adverse observation, and add no time; only the same pair's own passing evidence resumes it. The current frame may then start a fresh candidate under the idle selection rule; timing never transfers between pairs. Reaching `confirmation_duration` locks the pair and emits one `ConfirmationEvent`; later confirmed frames and recovery do not repeat it.

Confirmed interactions retain their pair while another pair passes. If a confirmed pair becomes exactly one nearby detected outline, the app may hold and cover that current outline for at most eight seconds, while explicitly marking the identity untrusted and coverage partial. The anchor follows the outline, and the hold requires continuously received frames; multiple observations, a distant outline, reset or scene change suppress it. This is a heuristic, not proof the outline contains both people: a participant can walk away unseen, or the outline may omit part of a body. Other failed cues or missing/ambiguous identity enter `RELEASING`. Unavailable cues with trusted identities can hold `CONFIRMED` for at most `unavailable_tolerance`. Release expires `release_delay` after the first adverse observation. Valid passing evidence from the same trusted pair before expiry restores `CONFIRMED` with no new event.

For confirmed/releasing updates separated by more than `max_observation_gap`, uncertainty starts at the previous update timestamp (or an already earlier adverse timestamp). If that uncertainty reaches the release delay, the old interaction expires before current evidence can recover it. Otherwise valid current evidence may restore the same lock. Release expiry returns to idle, clears timing/pair state, and skips selection on that frame; a subsequent candidate must start from zero.

### Invalidation and integration

Tracking/evidence metadata must match. Frame IDs/read timestamps must strictly increase. Evidence pairs must be canonical, unique positive ID tuples; passing pairs must contain three measured passing cues. Invalid inputs and duplicate observation IDs are rejected before any state mutation.

Interaction generations increase when a candidate starts or state is invalidated by reset, mode-off, scene/source-coordinate changes, candidate termination, or release expiry. One update can terminate a candidate and start another, advancing the generation twice; values are monotonic tokens, not event counts. Repeated disabled updates do not repeatedly invalidate. Explicit update reset and scene changes skip candidate selection and return to idle/disabled according to mode. `reset()` also clears the ordering baseline while preserving the generation counter and current mode.

`--interaction` automatically enables tracking/evidence and starts interaction mode enabled. Keys d/r apply toggle/reset on the next processed frame; both reset the evidence calculator so pre-control movement history cannot immediately qualify. The tracker retains its IDs. The diagnostic displays state, pair, observed progress, identity trust, generation, and reason; confirmation logging is once per event with pair and frame/read-time reference. Existing scenarios, timing, cleanup, and consent-gated still capture are retained. Plain, tracking-only, and evidence-only modes remain independent of this state machine.

Automated tests use synthetic observations and mocked capture/model inputs, including the real tracker/evidence/state-machine pipeline. Real participant trials, calibration, and human review remain pending. The identity-trusted flag is current association information; a retained locked pair never authorizes rendering stale masks.

## Task 2.4 — Current selected-pair cover contract

`scripts/cover.py` provides frozen `CoverConfig` and `CoverResult` records and the stateless `apply_cover(frame, metadata, tracking, interaction, config=None)` function. The input is an original source-sized uint8 BGR frame. All three metadata records must match, including timestamp, sequence, scene generation, dimensions, and transform. Duplicate or invalid assigned track IDs and malformed active pairs raise `ValueError`. Invalid/missing probability masks degrade coverage rather than contributing pixels. Inputs are never modified.

The result carries `metadata`, `interaction_generation`, `active_pair`, a new composited `frame`, boolean `target_mask`, float32 `alpha`, `status`, and `reasons`. Status is `inactive`, `covering`, `partial`, or `unavailable`. No history, previous target regions, cache, or inpainting results are retained. The caller must supply the actual source frame identified by the explicit metadata; array contents alone cannot prove frame provenance.

Only `CONFIRMED` and `RELEASING` states may render. The base cover uses trusted selected observations or the bounded single-outline blend hold above. The live diagnostic wraps it in `CoverStabilizer`: with only the selected pair or one accepted blend visible, it covers a padded rectangle around their outlines and retains the last envelope through an empty-detection gap for at most 0.6 seconds. The envelope may include background, miss moving or undetected body parts, or remain visible briefly after people move. It is labeled estimated/partial, never establishes identity, and is discarded on interaction or scene reset. With additional or unrelated observations, the stabilizer drops its history and uses the normal bystander-protected cover. Reset, mode-off, scene changes, and completed release clear covering.

### Provisional morphology and composition

`CoverConfig` exposes `threshold=0.5`, `min_component_area=16`, `max_hole_area=64`, `dilation_radius=2`, and `feather_radius=2`. All are finite and positive; threshold must also be <=1. Reference dimensions are 640×480. Areas multiply by source area / 307200; radii multiply by `min(width/640, height/480)`. Python rounding produces integer values, clamped to at least one pixel. These settings have not been calibrated on participants.

Each selected mask is thresholded inclusively, independently cleaned with 8-connected components, and dilated with an elliptical kernel. Components smaller than the area cutoff are removed; only enclosed background components of at most the hole limit are filled. Background touching any image edge is never filled. Cleaned, dilated selected masks are then unioned. Missing, invalid, below-threshold, or fully removed silhouettes yield partial coverage when the other selected silhouette remains usable, otherwise unavailable coverage. No rectangles are substituted.

All current non-selected masks, including observations without assigned IDs, supply protection. Their thresholded support is dilated by the sum of the scaled dilation and feather radii; it is not noise-filtered. A missing, invalid, or empty non-selected support suppresses covering for that frame. Protection is removed from both target and alpha, with partial status if clipping occurs and unavailable status if no safe effect remains. This conservative policy may leave target fragments visible; it cannot correct incorrect or inseparable model attribution.

Inside the target, alpha is exactly 1. Outside, Euclidean distance `d` from the target gives `max(0, 1-d/(feather_radius+1))` only while `d <= feather_radius`; farther pixels have zero alpha. Black is composited only at positive-alpha pixels with rounded uint8 output. Every zero-alpha pixel is copied exactly. Bystander protection takes precedence over covering and feathering. Moving targets never accumulate old regions.

### Diagnostic integration and evidence boundary

`--cover` enables the existing tracker, evidence calculator, and interaction machine, then composites the confirmation frame in the same iteration. Original and covered source-sized images appear side by side above the diagnostic dashboard. Labels, truthful coverage status/reasons, and **EMOTIONAL THREAT DETECTED** live in a separate strip; complete-dashboard fitting happens last. d/r controls remain next-frame actions, and still saving remains consent-gated and off by default. Previous modes are unchanged. No reconstruction module is called.

Synthetic/mocked checks establish selection, morphology, pixel preservation, same-update activation, and control behavior. No real participant accuracy, physical edge calibration, or measured camera-to-display latency is claimed. Live validation and human review remain pending; see `docs/TEST_REPORT.md`.

## Task 2.5 — Operator controls, presentation, and application timing

`run_diagnostic(..., operator=False)` and CLI `--operator` enable the existing tracker/evidence/interaction/cover pipeline with operator presentation taking precedence over diagnostic flags. Defaults are enabled defense, Standard sensitivity, and hidden debug. Previous modes preserve their presentation and timing behavior.

`scripts/operator_ui.py` defines frozen `SensitivityPreset` values, `PRESETS`, `OperatorControls`, `OperatorTiming`, `operator_status`, and `render_operator`. Presets change only `HugEvidenceConfig.proximity` / `arm_distance`: Low 1.25/0.40, Standard 1.50/0.50, High 1.75/0.60 in mean torso lengths. Confidence, association, movement, persistence, gap, release, and masking safeguards remain unchanged. These presets are synthetic-tested, provisional, and uncalibrated on real interactions.

Trackbar callbacks only queue an integer request. `OperatorControls.apply_pending()` changes the active preset once at the next processing boundary; unchanged/clamped endpoint selections are ignored. Keyboard [ / ] selects the same queued preset and synchronizes the trackbar. An actual change replaces the evidence calculator and requests an explicit update reset of the existing interaction machine; tracker IDs and the machine's monotonic generation counter are retained. Fresh movement history and candidate duration are required before covering can resume. d/r keep next-frame semantics and clear evidence history. Reset retains enabled mode and preset. Pending confirmation timing is cleared by reset or interaction invalidation; the optional reconstruction cache is described below.

`render_operator` requires matching tracking/interaction/cover metadata and source-sized comparison images. Both images are scaled identically within a canvas at most 1200×760, with labels/status/help rendered afterward at readable font sizes outside image pixels. Main statuses distinguish disabled/searching/candidate, covering/partial/unavailable, uncertain tracking, and release; confirmed/releasing states retain the alert while explaining actual coverage. Reconstruction is explicitly not connected. g shows the original diagnostic dashboard in a separate fitted window; closing it hides debug without terminating capture. Closing main, q, Esc, interruption, and errors use resource cleanup. Operator still saves contain the comparison/status view and remain explicit and consent-gated.

### Timing definitions

`OperatorTiming.observe(interaction, now)` timestamps the one-shot confirmation immediately after the state-machine update, before rendering or covering. Changed generations or inactive states discard pending event timing. `submit(frame_id, read_time, now, covered)` records distinct successful submissions after `imshow` and `waitKey` event pumping. Repeated/older frame IDs do not inflate rates; clock values must be finite, ordered, and no earlier than the frame read.

Processed rate is `(distinct submissions - 1) / (last time - first time)` using submissions within the latest two seconds. Fewer than two gives N/A. Application age is submission completion minus application-read time; it includes processing, debug rendering if enabled, and event pumping. It excludes unmeasured sensor/driver buffering and actual physical screen presentation. These metrics are not raw capture FPS or sensor latency.

Confirmation-to-cover is measured once per interaction generation, from confirmation computation to the first completed submission with positive cover alpha. Partial safe coverage counts as first visible cover; an unavailable mask waits for a later usable frame. Invalidated pending generations never produce a late sample. Age and delay histories retain at most 120 samples each for latest/p95 summaries. The main view shows the latest completed metrics, so a sample appears on the next render; latest cover delay can refer to an earlier interaction. The confirmation persistence requirement is not part of this delay. Startup/unavailable samples remain N/A rather than invented zeros.

Synthetic geometry, deterministic clocks, mocked capture/model/HighGUI integration, and rendered-array inspection verify the software contract. Live controls, operator usability, sensitivity calibration, and laptop measurements remain pending in `docs/TEST_REPORT.md`.

## Task 2.6 — Asynchronous reconstruction snapshot contract

`scripts/reconstruction.py` provides `ReconstructionConfig(long_side=320, timeout=120)`, frozen `ReconstructionRequest`, `ReconstructionResult`, and `ReconstructionStatus` records, `ReconstructionWorker.submit/poll/invalidate/reset/close`, and `ReconstructionController.update/reset`. `run_diagnostic(..., reconstruct=False)` and CLI `--reconstruct` opt into the worker and operator presentation. Existing modes do not start a reconstruction worker.

Requests own read-only source-sized uint8 BGR images and Boolean or binary uint8 target masks; dimensions must each be at least eight. They retain frame/read time, request ID, scene and interaction generations, pair and coverage. Submission begins immediately before request construction and includes snapshot copying. Results retain that request, source-sized uint8 BGR source and composite, a Boolean generated-region mask, reconstruction transform, provenance, adapter duration, load and warm-up durations, total latency and optional error. Source age is total latency plus submission time minus the source read timestamp; it does not include camera buffering.

The child loads Big-LaMa once, hashes its actual config and checkpoint once, and performs one isolated synthetic warm-up using the first request's processing shape before processing that request. Shape changes do not trigger another explicit warm-up. A restarted process repeats both operations. Loading and warm-up run off the application thread and count toward the active timeout. Failure stops the process and latches the current key until reset; stale results and errors are rejected using an invalidation epoch even if a key recurs. One active, one replaceable pending and one completion slot remain bounded.

The full original BGR frame becomes RGB and the binary application mask becomes 0/255. Aspect-preserving resizing uses actual rounded dimensions; symmetric padding is added at bottom and right to multiples of eight. The adapter rejects an empty resized mask and a wrong-shaped or non-finite model prediction before conversion. After padding removal, raw prediction and the actual inference mask are separately restored with nearest-neighbor interpolation. The generated-region mask is the restored inference mask intersected with the original mask; only those pixels in the source-sized composite are replaced by restored prediction. Thin regions lost by downsampling are not claimed; if no supported region survives, the request fails. Nearest-neighbor boundaries may be coarse. The transform records source, resized and padded dimensions, x/y scales and padding, separately from the perception identity transform.

The parent validates output dimensions, types, source pixels, generated support, transform, provenance and nonnegative finite timings before publication. The provenance includes actual config/checkpoint SHA-256, verified source revision, runtime versions, CUDA device and FP32 precision. Safe weights-only checkpoint loading and strict generator compatibility remain required. The synchronized adapter duration covers preprocessing, device transfer, inference and conversion, but not source restoration or parent validation. Total latency includes snapshot copy, queueing, process transfer, loading/warm-up on the first job, adapter, restoration and parent validation. No worker operation saves or uploads media.

### Selection, invalidation, and recovery

The original Task 2.6 controller requested one snapshot per interaction; Task 3.3 supersedes that scheduling limit. See the live composition update below.

The current key combines scene generation, source dimensions/transform, interaction generation, and selected IDs. Inactive states or identity uncertainty invalidate the current key. Key changes clear pending work, completions, and accepted previews; matching current keys and request IDs are required for completion acceptance. Old active computation can finish, but stale successes and errors cannot affect the current UI. Identity recovery within the same interaction does not create a duplicate attempt; explicit reset or a new interaction is required if its result was discarded.

Failure, invalid output, worker exit, or timeout returns an error and blocks inference across current and future keys until explicit worker reset. Obsolete inference errors remain discarded. The live app's r control resets worker errors/controller state and interaction/evidence; reconfirmation then permits a fresh request. Sensitivity, mode, source-dimension changes, and camera recovery invalidate work while preserving failure latches. On close, pending work is cleared and bridge/process cleanup has a two-second budget; failure to finish is reported.

### UI and evidence boundary

Successful results open a distinct source-attributed snapshot window, labeled as AI-generated rather than recovered ground truth. Closing it dismisses that result; reset/invalidation removes it. Current coverage status and scheduling are described in the Task 3.3 update below. Transition blending remains future work.

`python -m scripts.reconstruction --smoke` submits one synthetic request through the real process/adapter, prints identifiers/status/timing, and fails on unavailable CUDA. The November 15, 2026 CUDA smoke and repeated synthetic worker requests passed; prior CPU-only evidence remains historical. Event-controlled synthetic processes and mocked UI tests establish bounded scheduling, stale-result rejection, errors, and cleanup behavior, not live GPU responsiveness or reconstruction quality. See `docs/TEST_REPORT.md`.

## Initial rule and feature contract

This is a **provisional rule with implemented geometry/movement and timed confirmation, not a validated detector**. It targets two people visible in a stationary camera view, with shoulders, hips and at least one relevant arm sufficiently visible. Crowds, strongly obscured bodies, moving cameras, and people at substantially different depths are outside the initial supported scope.

- Each observation supplies a stable track ID, monotonic timestamp in seconds, source width and height, and MediaPipe image landmarks: left/right shoulders (11/12), elbows (13/14), wrists (15/16), and hips (23/24), including visibility. Both tracks must refer to the same source frame. Result-array positions are not track IDs.
- A landmark is usable only if its coordinates and visibility are finite and visibility is at least **0.5**. Convert normalized `(x, y)` to source pixels `(x × width, y × height)` before measuring Euclidean distances. Missing, invalid, or low-visibility landmarks are unavailable, not positive evidence.
- For each person, require both shoulders and hips. Compute shoulder midpoint `S`, hip midpoint `H`, torso center `(S + H) / 2`, and torso length `|S − H|`. Reject zero-length or otherwise invalid torso measurements. The pair scale is the mean of the two torso lengths. Divide all pair distances below by this scale.
- Proximity passes when torso-center distance divided by pair scale is at most **1.5**. Arm evidence passes when at least one visible wrist is within **0.5** pair scales of the other torso center, or the shortest distance from that center to a visible elbow–wrist segment is within **0.5** pair scales. For the segment, project the torso center onto the segment and clamp the projection to its endpoints; a zero-length segment is treated as its endpoint. A wrist requires a usable wrist landmark; a forearm requires both elbow and wrist. No usable arm evidence means unavailable, never a pass.
- As an initial movement experiment, compare the normalized torso-center distance over the preceding **0.5 seconds** for the same pair. It passes when both endpoint observations are valid and the distance has not increased by more than **0.25 pair scales**; otherwise it fails, or is unavailable when history is missing. This is a coarse crossing safeguard, not proof of an embrace. All geometric and movement thresholds need calibration on recordings.
- A candidate qualifies only while the same reliably associated pair has proximity, arm, and movement evidence passing. Accumulate **1.5 seconds** of observed qualifying time using timestamps, not frame count. Provisionally, adjacent qualifying observations may contribute at most **0.2 seconds** each; a longer gap or failed evidence resets the candidate. Unavailable evidence pauses it for at most **0.2 seconds** without adding time, then resets it; the first passing observation after a pause restarts the interval clock and adds no time. Ambiguous identity or a changed pair resets immediately. Provisionally release after **0.5 seconds** of separation or tracking loss; these gap and release values, as well as visibility and proximity thresholds, require calibration. Never infer unobserved time as positive evidence.

For an initial arithmetic check, a normalized point `(0.5, 0.25)` in a 640 × 480 frame maps to `(320, 120)`, not `(320, 160)`. If each torso is 100 pixels long and centers are 120 pixels apart, normalized proximity is `1.2` and passes; a visible wrist 40 pixels from the other center gives `0.4` and passes. If both arms are unavailable, or a close pair has no wrist/forearm within the threshold, arm evidence does not pass. Fifteen consecutive observed qualifying intervals of 0.1 seconds total 1.5 seconds; a single 1.5-second observation gap does not qualify.

#### Private clip and event labels

Use `Snn_Cnnn_scenario.ext`, with a unique session number, clip number within that session, and lowercase hyphenated scenario, for example `S01_C001_sustained-hug.mp4`. Assign each entire session to `tuning` or `evaluation` before tuning; never use clips from the same session in both. Keep recordings and their labels in private, access-controlled storage under the agreed consent and retention terms, not in Git.

Keep a matching UTF-8 JSON label file with the same basename and `.json` extension. Record `session`, `clip_id`, `split`, and an `events` array. Each event contains a unique `event_id` within the clip, `scenario`, `start_seconds`, `end_seconds`, `expected_participants` (anonymous session-local IDs), `expected_confirmation` (boolean), and `known_occlusions` (description or `none`). Times are seconds from the beginning of the clip, with start inclusive and end exclusive; they describe the annotated interaction, not a measured detector response. Use an empty `events` array only when no interaction is being annotated. Never put real names in filenames or labels.

Each line below is an illustrative separate JSON label file, not a recording or validation result:

```json
{"session":"S01","clip_id":"C001","split":"tuning","events":[{"event_id":"E01","scenario":"sustained-hug","start_seconds":1.0,"end_seconds":3.5,"expected_participants":["P01","P02"],"expected_confirmation":true,"known_occlusions":"none"}]}
{"session":"S01","clip_id":"C002","split":"tuning","events":[{"event_id":"E01","scenario":"brief-hug","start_seconds":1.0,"end_seconds":1.8,"expected_participants":["P01","P02"],"expected_confirmation":false,"known_occlusions":"none"}]}
{"session":"S02","clip_id":"C001","split":"evaluation","events":[{"event_id":"E01","scenario":"walking-past","start_seconds":2.0,"end_seconds":4.0,"expected_participants":["P01","P02"],"expected_confirmation":false,"known_occlusions":"brief arm occlusion"}]}
```


### Task 3.2 generated background cache

The reconstruction controller owns a source-sized uint8 BGR buffer and a separate boolean validity mask, keyed by scene generation, width, height, and source transform. At 640×480 these occupy approximately 1.17 MiB together. Both start empty; only the current scene is retained. Frames and reconstruction arrays are not modified or saved by the cache.

After the worker's epoch/key checks and the controller's current interaction, scene, pair, and request-ID checks, a successful result is validated before admission. Only its boolean generated mask is eligible; copied source pixels outside it never become valid. Existing valid pixels win overlaps, and repeated results do not change them. Scene key changes replace the buffers; explicit reset clears them and advances the worker epoch. Request IDs are not reused on reset, including when the diagnostic's default numeric scene generation remains unchanged.

For each aligned frame, `effect = alpha > 0`, `replacement = effect & validity`, and `fallback = effect & ~validity`, provided the current cover has an opaque target and trusted pair identity, the bounded single-outline blend hold, or the short estimated envelope. Cached pixels blend with current source pixels through the cover alpha. Alpha is exactly one throughout the target interior; invalid support retains existing cover, and outside-effect pixels remain exact. Same-scene cache survives mode-off and new interactions, but inactive or suppressed targets cannot apply it. Failures retain cover and report unavailable.

### Task 3.3 update — live composition and scheduling

In `--reconstruct` mode, perception runs in a separate spawned CPU process. Other diagnostic modes retain their synchronous path. `PerceptionRequest(metadata, read_ns, frame)` owns a read-only BGR source. `PerceptionResult` retains that request, a serializable `PerceptionFrame`, inference milliseconds, completion nanoseconds, and an optional error. `PerceptionWorker.submit/poll/invalidate/close` manages one active request, one replaceable newest pending request, and one completion, with a 120-second timeout including startup. The model initializes once per process. Invalid output, process exit, or timeout latches an error until explicit reset; shutdown allows two seconds, terminating blocked inference when necessary.

The main thread captures and pumps controls while the worker performs conversion, VIDEO-mode inference, and observation adaptation. Tracking, evidence, interaction, cover, reconstruction scheduling, and rendering consume each accepted completion once, using its exact original frame and metadata. Both comparison panels therefore show the same source frame. Worker epochs reject pre-control work; strictly increasing source IDs/timestamps and current scene/dimensions are required before tracking. A provisional 1,000 ms application-read-to-main-thread-consumption limit rejects late observations. Held aligned comparisons expire at the same age, clearing interaction work and showing a neutral waiting/stale screen. This is application timing and requires calibration.

Reset increments scene generation, clears cache/association state, invalidates both workers, and permits failed workers to retry after confirmed teardown. Mode and sensitivity changes immediately invalidate pending work and interaction evidence while retaining same-scene cache. Source-dimension changes advance scene generation and clear cache while preserving error latches. Perception invalidation can allow obsolete native inference to finish, but its result or error cannot alter current state. Reconstruction invalidation retains its existing epoch and generation checks.

The footer/summary distinguishes captured frames, accepted processed frames, replaced pending frames, stale observations/expired held comparisons, and worker-discarded completions. Redraws add no timing samples. Scenario intervals exclude queued source frames captured before the scenario key. Inference timing measures the model call in the child; asynchronous diagnostic-loop timing measures the main-thread iteration and excludes concurrent worker time.

The controller retains one issued active request and at most one newest useful pending original-frame/mask snapshot. Current need excludes valid cache and active support. A completion is accepted only for the issued request and current scene, coordinates, interaction and pair while trusted identity, the bounded blend hold, or a short estimated envelope remains valid; it is admitted before the current need is reevaluated and another job is submitted. Cache overlap never overwrites earlier valid pixels. Unsupported downsampled support and pixels not generated by an accepted request are blocked for the interaction to avoid retry loops. Inference errors and timeouts require explicit reset; no parallel GPU job is introduced.

The November 16 audit corrected pending snapshot freshness. Advancing source-frame metadata refreshes a useful pending request even when its target mask is unchanged. The issued active request retains its original source and identity. Regression tests verify the refreshed source reaches submission and malformed issued results leave cache storage unchanged.

### Task 3.1 runtime inventory — November 16, 2026

The verified reconstruction environment is `E:\BitterVision\.venv-repro`, Windows x64, Python 3.12.10, pip 26.3, NVIDIA RTX 4050 Laptop GPU (6,141 MiB), driver 616.92, PyTorch 2.12.1+cu132, torchvision 0.27.1+cu132, CUDA wheel runtime 13.2, FP32 on cuda:0, NumPy 2.5.4, and OpenCV 5.0.0. The original `.venv` remains the earlier CPU test environment. `requirements.txt` and `requirements-torch.txt` pin all 49 installed runtime distributions. Only installer pip is additional. The clean environment passed exact pin comparison, dependency consistency, pose initialization, real CUDA reconstruction, and the automated suite.

Big-LaMa uses source revision `786f5936b27fb3dacd2b1ad799e4de968ea697e7` and the `smartywu/big-lama` archive revision `05cb2be7f8dbe6ca7c6e78f4fc827a4b2baaa4a`. Locally reverified SHA-256 values are config `4FDEED49926E13B101C4DD9E193ACEC9E58677DFDB4BA49DD6A3A8927964E2A7`, checkpoint `FCCB7ADFFD53EC0974EE5503C3731C2C2F1E7E07856FD9228CDCC0B46FD5D423`, and archive `F1B358CA24093B93A106183B98A3DEA6E8ED09F3B43EA7251EB2C81E7B4575F6`. Checkpoint terms/provenance review remains pending as recorded in Task 1.5. Setup and verification commands are in README and the November 16 test report.

The main status reports partial coverage for missing selected silhouettes or bystander clipping; reconstructing while fallback remains and work can progress; and unavailable when fallback cannot currently be processed. PEACE RESTORED requires a trusted confirmed/releasing interaction, nonempty target, complete selected-pair cover status, full valid replacement, and no fallback. It is removed as soon as any condition fails. The generated cache assumes a static scene; reset after camera or scene changes.

The cache assumes a mostly static scene and cannot detect camera movement, lighting changes, or moving background objects. Reset manually after moving the camera or materially changing the scene. Reconstructed content is synthesized rather than recovered; live quality and edge calibration are not established.

### Task 3.4 boundary investigation

The target interior is opaque in the cover result. Before Task 3.4, the
reconstruction met an outward band that blended black with the current frame.
The controller now requests the full guarded positive-alpha support and blends
validated cached predictions through that same outward alpha. Missing generated
support retains the cover, and status remains incomplete while fallback exists.
The worker's nearest-neighbor mask downsampling and restoration can lose thin
support; those target pixels remain opaque fallback, not valid generated content.
Accepted cache pixels win overlaps when new generated regions are admitted. No
temporal transition or mask averaging is implemented. The visual severity of the
outer boundary and cache joins has not been assessed on a consented scene.

The 640×480 dilation/feather defaults of 2/2 are provisional. Both radii scale
by the smaller source-dimension ratio, rounded and clamped to one pixel; inference
uses a 320-pixel long-side cap with right/bottom padding to multiples of eight.
The diagnostic accepts `--dilation` and `--feather`, validated by `CoverConfig`,
while retaining these defaults pending calibration.

### Task 3.4 calibration interfaces

`scripts/boundary_calibration.py` provides explicit `capture`, `replay`, and `review`
commands. Capture uses the production bounded perception worker and tracker,
with operator-selected trusted pair IDs. Pressing c starts lossless sampled
recording. Its version-1 manifest stores original frame metadata, identity
coordinates, landmark/track evidence, and relative PNG/float32 NPZ paths.
Replay loads arrays with pickle disabled and validates source/mask alignment.

Manual-pair `InteractionResult` records are confined to the calibration tool,
labeled explicitly, and still use production identity and bystander safeguards.
Replay uses `apply_cover`, `ReconstructionController`, and the real spawned
worker. A measurement subclass adds per-request CUDA allocation/reservation
peaks without changing generator behavior or the request/result contract.
One model process is retained across variants, with explicit cache reset between
variants and between every frame of the per-frame baseline.

Each replay invocation samples at most 20 identical source indices and stops
within its 900-second budget, preserving partial artifacts on failure. Reports
include owned output masks, status, request counts, timings/provenance, sampled
device-wide memory, and mean absolute generated-pixel changes in shared opaque
interiors. Source context and real scene changes can influence those differences;
there is no hidden-scene ground truth. Cold startup is present in the first
request's total time. Local review records visited frames and a selected variant,
without automatically certifying visual quality or modifying runtime defaults.

### Task 3.5 recovery contract — November 16, 2026

In `--reconstruct` mode, initial-open/read failure releases the capture and clears scene-bound state, then displays a camera-unavailable screen with active controls. The c key releases any existing capture and attempts the configured index once through the existing backend order. It advances scene generation, clears cache/interaction/evidence and queued perception/reconstruction, and preserves monotonically increasing frame IDs/read times. An unsuccessful attempt requires another c keypress. The unavailable UI pumps events at 30 ms intervals. Native camera calls remain driver-dependent; software tests mock their outcomes.

`ReconstructionWorker.reset(*, retry=True)` and `ReconstructionController.reset(*, retry=True)` preserve the existing explicit-reset default. With `retry=False`, they clear pending/cache state while retaining inference failure latches. The live r key uses retry=True. Camera recovery and automatic source-dimension changes use retry=False. Perception retains `invalidate(retry=False)` with explicit retry on r. These controls invalidate epochs immediately; active computation can finish serially without publishing obsolete results. Only identity source coordinates are supported; unsupported transforms are rejected at the metadata boundary.

`scripts/worker_lifecycle.py` centralizes confirmed process exit and bounded termination/kill escalation for both workers. Unstarted processes are handled without joining them. Queues are replaced only after the prior process is confirmed stopped. A process surviving termination blocks future inference; reset can clear that block only after exit is confirmed. The bridge thread owns teardown and replacement, avoiding concurrent main-thread process-start/termination races. Normal shutdown retains the two-second budget. Lifecycle blockers remain visible even if the original computation's epoch is obsolete, because the surviving process still prevents replacement.

Current reconstruction errors latch across interactions and scene keys. Model-load, invalid-output, timeout, and injected memory exhaustion use the same error/status path. Current-frame cover and valid same-scene cache remain usable where identity/masks permit; uncertain identities suppress the effect immediately. The existing timestamp-based release delay bounds interaction state after loss, and the display's age limit bounds held comparisons when fresh perception stops.

Task 3.4's replay now checks its deadline after mask preparation and immediately before controller updates, preventing expired work from entering inference. The corrected regression verifies prior output survives and worker submission is untouched. Participant calibration and local visual review remain deferred.

### Task 3.6 measurement contract — November 17, 2026

`PipelineMetrics` is opt-in on `run_diagnostic` and the camera CLI's
`--metrics-output`. It streams numeric events to JSONL and atomically replaces a
JSON summary at shutdown. It retains no image history. Full-run timing
distributions use 1 ms upper-bound histogram bins capped at 120,000 ms; overflow
counts and exact maxima remain visible, and an overflowing percentile is null.
Only the newest 120 thirty-second windows are retained, while full-run counts
and histograms remain intact. Duplicate UI redraws add no processed samples.

Distinct processed rate is `(count - 1) / (last submission - first submission)`;
whole-run rate additionally includes startup and teardown. Capture reads count
application deliveries, separately from the benchmark source's offered 30 fps.
Application age starts after a successful capture read and ends after OpenCV
submission/event pumping. Sensor buffering and physical presentation are outside
this boundary. Stage timings include source/perception transport, tracking,
rules, cover, controller/composition, operator rendering and main processing.
Rules timing also includes any enabled diagnostic evidence rendering.

Confirmation-to-cover ends at the first distinct submitted frame with positive
cover alpha. Request-to-usable-display ends when accepted generated support
intersects the current replacement mask; full replacement is not required.
Invalidations/endings without replacement are counted instead of silently
assigning a zero delay. Failed requests have separate error records and do not
enter successful reconstruction latency distributions. Actual engine request
index identifies cold versus resident work; the first accepted result per PID
is reported separately and may already be resident. Load/warm-up is recorded once
per observed PID, including when its cold result was discarded. Model startup
or work invalidated before acceptance is still visible in worker counters but
does not become a successful latency sample.

Workers expose locked slot/cumulative statistics. The metrics collector checks
each active, pending and completion slot against its one-item bound. Controller
pending replacement and age are also recorded. Device-wide GPU samples are
taken at 250 ms and may miss short peaks. Bounded sample retention preserves
full-run peak use/minimum free memory. Per-request CUDA framework peak allocated
and reserved memory are recorded in LaMa provenance, together with worker PID.
Those framework peaks reset after initialization/warm-up and exclude their
transient allocations; device-wide sampling spans startup as well as inference.

`benchmark_pipeline.py` injects a paced synthetic source and either real
MediaPipe or deterministic pose/mask observations into the application entry
point. Controlled observations bypass MediaPipe cost; they are not detection
benchmarks. Source ticks drive approach, sustained interaction, movement,
separation and bystander intervals. All resolution cases use the same offered
source/observation profile and settings, although backpressure changes which
ticks are delivered. The real-MediaPipe synthetic control can produce no people,
so reconstruction is unmeasured there. Native display submission is the default;
headless runs are explicitly labeled proxies. No real camera or recording is
used by this benchmark.

The isolated FP16 probe uses the pinned model and production 320-pixel shape,
retains FP32 baseline/provenance, and records incompatibility rather than
changing upstream FFT operations or adopting mixed precision. Production remains
320/FP32, with dilation/feather 2/2, pending representative scene quality review.

The Task 3.5 audit additionally clears active-job metadata only after confirmed
process exit during teardown. A real spawned-process regression covers a
quarantined worker refusing replacement, confirmed exit, explicit reset, and
successful fresh work. Physical camera and scene validation remains deferred.

### Task 3.7 integrated validation contract

`scripts.integrated_validation` has capture/review/report commands. Capture calls
the normal `run_diagnostic` reconstruction path with optional `on_capture`,
`on_processed`, `on_key`, `trial_status`, and `initial_sensitivity` arguments.
Hooks are used in reconstruction mode. Captured metadata follows source-dimension
invalidation; processed callbacks receive the exact source, submitted comparison,
tracking/interaction, controller, submission timestamp and current controls.
They run on the main thread; the recorder copies sampled arrays into a writer
queue with at most two waiting items. Normal callers retain existing defaults.

The writer stores lossless source/comparison PNG samples at up to 10 Hz per
stream with frame IDs, read timestamps, source/image dimensions, scene and clip
IDs in JSONL. Every saved comparison includes a `paired_source_path` to its exact original
PNG, independently of the paced raw capture stream. Both arrays are owned by
the same bounded writer item and use the comparison's source frame ID/time.
Numeric processed observations retain confirmation/generation,
trusted identity, settings, replacement/fallback counts and status. Pre-recording
sources cannot enter a new clip. Recording starts only on v and does not require
a detected pair, allowing missed detections to remain evidence. n advances the
case only while stopped. Each clip is bounded at 60 seconds; capture sessions
are bounded at 20 minutes. Writer failure disables recording, and unconfirmed
two-second teardown marks recordings incomplete rather than claiming cleanup.

Version-1 session/label records extend the existing session-local anonymous-ID
scheme. Operator-reviewed intervals are start-inclusive/end-exclusive. Only
complete clips with source/comparison evidence and reviewed pass/fail labels
enter counts; unmeasured/unreviewed clips remain excluded. Matching is one-to-one,
duplicate generation observations do not inflate detections, and extra
confirmations count as false positives. Precision/recall retain denominators;
false triggers/minute uses reviewed negative duration. Visual judgments and
detector event counts are separate. Auxiliary controls are excluded from primary
event metrics. Real identity preservation still requires local human inspection.

Tuning/evaluation reports stay separate. --freeze requires all 15 primary tuning
scenarios reviewed at one unchanged setting, and stores the recorded runtime
fingerprint and settings. Evaluation requires that freeze, initializes its
sensitivity, rejects runtime mismatch and settings changes, and retains failures.
The fingerprint covers scripts and dependency requirements, alongside actual Git
revision/dirty state and model provenance in metrics. Freeze is not quality
approval. Offline MJPG exports preserve timestamp gaps by resampling and are
explicitly review media, not performance evidence. Footage remains ignored/local
until team deletion. The optional f fault exists only in the validation failure
scenario and raises once on actual work without allocating excessive memory.
