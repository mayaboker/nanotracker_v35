# Runtime appearance scoring

`NanoTrackORT` keeps NanoTrack's classifier and box-selection algorithm and adds
an optional appearance score from the existing backbone. The backbone is not
claimed to be triplet-loss-trained, so this score is an appearance consistency
signal rather than guaranteed identity recognition.

## Public interface

```python
from nanotracker import NanoTrackORT

tracker = NanoTrackORT(
    appearance_scoring=True,
    appearance_weight=0.25,
    appearance_threshold=0.5,
    template_update_mode="adaptive",
    template_update_threshold=0.8,
    template_update_rate=0.1,
    template_fc_hz=2.0,
)
tracker.init(frame, (x, y, width, height))
result = tracker.update(frame)

print(result.success)
print(result.bbox)
print(result.score.combined_score)
print(result.score.reference_similarity)
print(result.score.template_similarity)
```

`update()` returns a frozen `TrackingResult` with a `TrackingScore`. The score
contains classifier confidence, reference and adaptive-template cosine
similarities, the combined score, acceptance, and whether the template changed.

The other public methods are:

- `init(frame, bbox)` initializes geometry and both appearance templates.
- `reseed(frame, bbox)` replaces geometry and both templates.
- `refresh_template(frame, dt=None)` manually refreshes the adaptive template.
- `new_target()` creates independent target state sharing ONNX sessions.
- `bbox` returns the current `x, y, width, height` box.
- `last_score` returns the latest `TrackingScore`.

## Dynamic template updates

The initial reference embedding never changes during ordinary tracking. This
protects against gradual drift. The adaptive template can change only when
`template_update_mode="adaptive"` and both classifier and appearance checks
pass.

```python
tracker = NanoTrackORT(
    appearance_scoring=True,
    template_update_mode="adaptive",
    template_update_threshold=0.8,
    template_update_rate=0.1,
)
```

The adaptive embedding uses a normalized exponential update:

```text
new_template = normalize(
    (1 - template_update_rate) * old_template
    + template_update_rate * candidate_embedding
)
```

Adaptive mode is the default. Use `template_update_mode="fixed"` to disable automatic updates. A manual
`refresh_template()` is still available when the caller knows the current box
is trustworthy. Use `reseed()` when the target has been deliberately recovered.

`template_fc_hz` controls the existing pixel-template low-pass filter. It is
independent from the embedding update rate.

## Score calculation

Cosine similarity is in `[-1, 1]`. Appearance confidence maps it to `[0, 1]`:

```text
appearance_confidence = (cosine_similarity + 1) / 2
```

The combined score is:

```text
combined_score = (1 - appearance_weight) * classifier_confidence
               + appearance_weight * appearance_confidence
```

The first implementation uses appearance scoring for acceptance and reporting.
It does not change NanoTrack's candidate-box ranking.

