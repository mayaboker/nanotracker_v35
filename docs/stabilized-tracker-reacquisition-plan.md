# Implementation plan for another codebase

Use this brief to guide an LLM implementing the change in a target repository.

## Objective

Prevent a camera-stabilized tracker from displaying an oversized bounding box when a target leaves the frame and returns. Preserve the existing detector, appearance model, and motion filter interfaces where possible.

## Instructions

1. **Trace the bounding box through the tracker.** Find where the tracker initializes its box, picks a candidate, checks confidence, corrects the motion filter, sets the next search crop, and draws the result. Identify which coordinates each step uses. If a replay clip is available, capture the raw candidate, filtered box, displayed box, and confidence around target loss and return before editing.

2. **Apply camera stabilization to the box center only.** Convert `(x, y, width, height)` to a center, transform that point into stabilized coordinates, and keep `width` and `height` in raw-frame pixels. On output, inverse-transform the filtered center and reconstruct the raw-frame box using the filtered dimensions. Use the same conversion for initialization, correction, and prediction-based search. Transforming all four corners and enclosing them in an axis-aligned rectangle in both directions can inflate the displayed box under camera rotation.

3. **Freeze size while the tracker is estimating.** On a missed or rejected measurement, keep the motion filter's predicted center and center velocity. Restore the dimensions from before that frame's prediction and zero the size velocity. For an OC-SORT-style state, restore `area` and `aspect_ratio`, then clear `area_velocity`. If the filter is shared, make this behavior opt-in to preserve existing behavior for other callers.

4. **Check the candidate's size before accepting reacquisition.** Keep the existing detection and appearance checks. While recovering from estimation, also compare the candidate's width and height independently with the last confirmed dimensions. Start with a symmetric `1.75×` limit, so each dimension must fall between `last / 1.75` and `last × 1.75`. Keep the last confirmed dimensions unchanged while candidates are rejected. On the first accepted frame, correct the center using the normal filter, initialize size from the accepted box, and zero size velocity. Resume normal size filtering on later accepted frames.

5. **Use filtered dimensions for the search crop after an extended loss.** Start with 15 consecutive estimated frames as the threshold. Once the target is reacquired after such a gap, center the next crop on the accepted candidate and use the filtered width and height as the crop's target geometry. Use the existing geometry setter so the update preserves the appearance template. Reset the loss counter and search behavior when initializing a new target. Treat `1.75×` and `15` as starting values and document any adjustments for the target codebase.

## Verification

- **Camera rotation.** A stationary rectangular target retains its width and height when its center is mapped into stabilized coordinates and back.
- **Tracking loss.** A filter with nonzero size velocity keeps moving the center and holds the last confirmed dimensions over multiple missed frames.
- **Reacquisition.** A high-confidence candidate with an oversized width or height is rejected. A later plausible candidate is accepted, and its size carries forward without the previous size velocity.
- **Search feedback.** After an extended gap, the next search uses the filtered dimensions around the candidate center. Short gaps preserve ordinary search behavior.
- **Video replay.** Compare before and after at target return, during recovery, and on the final frame. Report box overlap or center error alongside box dimensions. A box can stay small while following the wrong object.

In the original `car1` replay, these changes reduced the adaptive-mode box at frame 835 from **180 × 183** to **41 × 47**, compared with a **36 × 45** annotation. The final box still ran tall because the model candidate itself stretched. The stabilization fix addresses geometric inflation, while candidate quality still depends on the tracker.
