# Technical Notes

These definitions remain subject to calibration. Task 2.1 perception/tracking is implemented; the hug-rule definitions below remain a specification for later tasks.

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

#### Initial rule and feature contract

This is a **provisional specification, not an implemented or validated detector**. It targets two people visible in a stationary camera view, with shoulders, hips and at least one relevant arm sufficiently visible. Crowds, strongly obscured bodies, moving cameras, and people at substantially different depths are outside the initial supported scope.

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

