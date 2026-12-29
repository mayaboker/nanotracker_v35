# From a video frame to a tracked bounding box

**The stored box tells NanoTrack where to look. The target template tells it what to look for.** On the first frame, the playback loop calls `init(frame, bbox)` with a known target box. NanoTrack saves the target's center, size, and template features. For each subsequent frame, the loop calls `update(frame)` and gets a `TrackingResult`. Its `bbox` is `(x, y, width, height)`, with the top-left corner and dimensions in pixels of the current video frame. [Plain playback loop](../scripts/track_car1.py) · [Stabilized playback loop](../scripts/track_car1_stabilized_kalman.py)

## Block diagram

The stabilized playback loop calls `StabilizedKalmanTracker.update(frame)` once per new frame. The previous **filtered output** determines where to search. The camera stabilizer first moves that center into the new frame, and NanoTrack looks for the target there. [Wrapper entry point](../src/nanotracker/stabilized_tracker.py)

```mermaid
flowchart LR
    Seed["First frame + seed box"] --> State["Kalman state"]
    Seed --> Template["Target template features"]
    Frame["Decoded raw frame"] --> Camera["CameraStabilizer: track background corners"]
    State -->|Exclude previous box| Camera
    Camera -->|Previous-to-current homography| Anchor["Move the filtered center into this frame"]
    State --> Anchor
    Anchor -->|Projected center| Crop["Square search crop"]
    Camera --> Corners["Project four corners of last confirmed dimensions"]
    State --> Corners
    Corners -->|Required width and height around projected center| Crop
    Frame --> Crop
    Crop --> Backbone["Backbone extracts search features"]
    Backbone --> Head["Tracking head"]
    Template --> Head
    Head --> Visual["Select a candidate and score it"]
    Anchor --> Predict["Kalman motion prediction"]
    Predict --> Fuse["Correct or hold"]
    Visual -->|Acceptance gates and measurement noise| Fuse
    Fuse --> Output["Filtered bbox in current pixels"]
    Fuse -->|Posterior for next frame| State
```

| Component | Input | What it supplies |
| --- | --- | --- |
| Video loop | Decoded frames and initial box | One seed for initialization, then one frame per update |
| Crop geometry | Current frame and stored center and size | A local image patch resized for the backbone |
| Backbone and tracking head | Search patch and stored template features | A target score and four box-edge distances at each grid location |
| Box selection and scoring | Model outputs and previous geometry | A visual measurement with its confidence and acceptance |
| Optional stabilized Kalman wrapper | Scene motion and NanoTrack result | A filtered output box for the caller and the next search |

## Flow diagram — where does NanoTrack search on this frame?

```mermaid
flowchart TD
    Frame["Receive new frame"] --> Guide{"Stabilized wrapper active?"}
    Guide -->|Yes| Motion["Estimate camera homography or use identity"]
    Motion --> Anchor["Project previous filtered center"]
    Motion --> Corners["Project four corners around that center"]
    Corners -->|Widen crop when needed| Crop
    Anchor --> Predict["Predict Kalman target motion"]
    Guide -->|No| Stored["Use the stored NanoTrack box"]
    Anchor --> Crop["Center a square crop at the search anchor"]
    Stored --> Crop
    Crop --> Prep["Pad at image edges if needed, then resize to 255 × 255"]
    Prep --> Match["Match template features on a 15 × 15 grid"]
    Match --> Valid{"Finite outputs and positive box-edge distances?"}
    Valid -->|No| Fail["Keep current search box and report NanoTrack failure"]
    Valid -->|Yes| Rank["Rank candidates by target score, geometry, and center preference"]
    Rank --> Save["Store winning center and smoothed size"]
    Save --> Gate["Apply confidence and optional appearance checks"]
    Gate --> Visual["NanoTrack measurement and score"]
    Fail --> Visual
    Visual --> Plain["Plain tracker returns visual result"]
    Visual --> Accept{"Wrapper: success, template and reacquisition gates pass?"}
    Accept -->|Yes| Correct["Correct prediction using score-scaled measurement noise"]
    Accept -->|No| Hold["Hold predicted center and freeze size"]
    Predict --> Correct
    Predict --> Hold
    Correct --> Result["Return filtered box and retain it for the next frame"]
    Hold --> Result
```

### 1. Choose the crop in video pixels

Plain NanoTrack starts from the seed position and centers subsequent crops on the selected candidate. In stabilized mode the wrapper supplies the camera-corrected filtered box before every crop. Its side grows with the stored box dimensions so the model sees some surrounding scene. For a box of width `w` and height `h`, the tracker adds `p = 0.5 × (w + h)` to each dimension. The template context side is `sqrt((w + p) × (h + p))`. The search crop side is that length multiplied by `255 / 127` and rounded to a whole pixel.

In stabilized mode, the wrapper also projects the four corners of the last confirmed box dimensions about the previous filtered center. It measures the farthest corner from the projected center on each axis, applies the same context formula to those extents, and uses the larger crop. A horizon crossing or a proposed enlargement beyond the longest frame dimension falls back to the ordinary crop. Expanded crops use their actual source-to-model scale when decoding candidates. Only the visual measurement and Kalman filter update the target dimensions.

For a **40 × 40** target, the template context is **80 × 80** pixels. In the next frame, NanoTrack searches a **161 × 161** square around the stored center and resizes it to **255 × 255** for the backbone. If the target is near an edge, the crop keeps its center. Pixels outside the image are filled with the first frame's mean BGR color. [Crop geometry](../src/nanotracker/_geometry.py)

### 2. Choose a location inside the crop

The head compares the search features with the template features on a **15 × 15 grid**, giving 225 candidate locations. Each location predicts a target probability and distances to the four edges of a candidate box. Ranking penalizes abrupt changes in size or aspect ratio. A Hann window gives more weight to locations near the crop center, while a strong match farther from the center can still win.

NanoTrack converts the winning offset back to video pixels, moves the center, and smooths the width and height. It stores this geometry **before** applying the classifier threshold and optional appearance check. In plain NanoTrack a valid candidate can therefore move the next crop even when `success` is false. Invalid model outputs take the earlier failure branch in the diagram and preserve the geometry used for that search. In adaptive mode, an eligible match also updates the template used on later frames. [Tracker update](../src/nanotracker/tracker.py) · [Detailed scoring flow](tracker-update.md)

## How stabilization changes the search and output

1. **Estimate scene motion.** Track strong corners across half-resolution frames, with a feature budget per quadrant and the previous filtered target box masked out. A forward–backward optical-flow check discards inconsistent matches. RANSAC fits a projective homography, requiring at least half the remaining matches to agree, eight inliers by default, and support in at least three quadrants. Convert the entire matrix to full-resolution pixel coordinates. A failed estimate contributes an identity step. [Camera stabilizer](../src/nanotracker/stabilization.py)
2. **Prepare the search and motion prediction.** Apply the previous-to-current transform to the previous filtered center. This supplies both the new search center and the corrected Kalman position. The local projective Jacobian maps position uncertainty and cross-covariances. Dimensions and velocity components keep their values during camera compensation. The filter then predicts one frame of target motion. [Kalman state and prediction](../src/nanotracker/kalman.py)
3. **Measure the target.** NanoTrack searches the original frame around the corrected anchor, returning its candidate and existing classifier and appearance scores. [Visual tracker](../src/nanotracker/tracker.py)
4. **Fuse and report.** A successful visual result must meet the raw template-similarity threshold. During reacquisition both dimensions must also be plausible relative to the last confirmed size. An accepted box corrects the Kalman prediction using measurement noise multiplied by `1 / max(combined_score, 0.05)`. A score of 0.5 doubles baseline measurement noise. For an accepted box below 65% of the median area from the last 30 accepted size updates, the filter corrects the center, holds the reference dimensions, and clears area velocity. Five consecutive smaller measurements with dimensions within 20% of each other allow size correction to resume. If a gate fails, the filter keeps its predicted center and freezes its size. Both paths produce the next search anchor. The result's `success` and `score` describe NanoTrack, while `used_estimation` reports a skipped correction. [Fusion and output](../src/nanotracker/stabilized_tracker.py)

For example, if a parked car and its surroundings shift 20 pixels right, a previous filtered center at x = 100 moves to x = 120 **before inference**. NanoTrack searches there. The returned filtered center is already in the displayed frame’s coordinates.
