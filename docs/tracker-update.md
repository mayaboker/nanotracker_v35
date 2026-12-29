# How NanoTracker updates one frame

NanoTracker follows one target by looking for it near its last known position.
At startup, `init(frame, bbox)` takes a frame and a known target box. It crops
the target and saves its features as a **template** for matching later frames.
It also saves a **fixed reference embedding**, a compact description of what
the target looked like at initialization.

For each subsequent frame, the video loop calls `update(frame)` once. The
update uses the previous box to decide where to look, estimates a new box,
and reports how much confidence to place in it.
See [the stabilized playback loop](../scripts/play_stabilized_tracker.py) and
[`NanoTrackORT.update()`](../src/nanotracker/_tracker.py).

## The per-frame flow

```mermaid
flowchart TD
    Start["Initialize once with a frame and a known box"] --> Read["Read next frame"]
    Read --> Prepare["Validate frame and dt, then crop around the previous box"]
    Prepare --> Infer["Extract search features and match them against the template"]
    Infer --> Valid{"Valid model output?"}
    Valid -->|No| Fallback["Return previous box with success = false"]
    Valid -->|Yes| Select["Rank candidates and store the selected box"]
    Select --> Appearance{"Appearance scoring enabled?"}
    Appearance -->|No| Score["Apply confidence thresholds and assemble result"]
    Appearance -->|Yes| Compare["Compare with fixed reference and current template"]
    Compare --> Adapt{"Eligible for template adaptation?"}
    Adapt -->|Yes| Refresh["Update the adaptive embedding and template features"]
    Adapt -->|No| Score
    Refresh --> Score
    Fallback --> Next["Next frame, if available"]
    Score --> Next
    Next --> Read
```

1. **Prepare the search crop.** Check that the tracker is initialized, validate
   the BGR frame and elapsed time, then crop around the previous center. The
   crop includes context around the box so it can capture nearby motion.
2. **Run the models.** The backbone extracts search features. The tracking
   head compares those features with the saved template features and returns
   class scores and distances to the four box edges. A nonfinite output or a
   nonpositive edge distance produces a failed result with the previous box.
3. **Choose the box.** Rank candidates using classifier confidence, penalties
   for changes in scale and aspect ratio, and a window that favors positions
   near the previous center. Store the selected box before applying the
   acceptance thresholds. A valid candidate can therefore set the next
   search location even when its result has `success=False`.
4. **Report confidence.** If appearance scoring is enabled, require both the
   classifier and appearance thresholds to pass. Otherwise, acceptance uses
   the classifier threshold alone. The returned `TrackingResult` contains
   `success`, the current `bbox` in pixel `(x, y, width, height)` coordinates,
   and the individual and combined scores.

## When the template adapts

Appearance scoring crops the selected target again and compares its embedding
with the fixed reference and the current adaptive template. Each cosine score
maps from `[-1, 1]` to `[0, 1]` using `(similarity + 1) / 2`. The lower of
the two becomes the appearance confidence.

For example, raw cosine scores of `0.70` against the reference and `0.90`
against the adaptive template give an appearance confidence of `0.85`. With
the default template-update threshold of `0.80`, the frame can refresh the
template if the tracker is in adaptive mode and the classifier passes its
threshold. If the reference match drops to `0.20`, the confidence becomes
`0.60` and the current template stays in place.

On an eligible frame, the default blend is **90% previous template embedding
and 10% candidate embedding**, followed by normalization. The tracking head
uses the candidate's feature tensor on the next frame. The fixed reference
stays anchored to the last initialization or reseed. The result's
`score.template_updated` flag records whether this frame changed the template.
See [appearance evaluation](../src/nanotracker/_appearance.py) and the
[appearance scoring reference](runtime-appearance-scoring.md).
