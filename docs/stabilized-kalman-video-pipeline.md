# Stabilized NanoTrack video pipeline

[`track_car1_stabilized_kalman.py`](../scripts/track_car1_stabilized_kalman.py)
plays a prerecorded video and follows one object from a first-frame bounding
box. The script handles input and playback. The `nanotracker` package handles
decoding, camera-motion estimation, visual tracking, and Kalman filtering.

## Pipeline block diagram

```mermaid
flowchart TD
    VIDEO["Input video"] --> DECODE["Decode BGR frames"]
    DECODE --> FRAME["Current video frame"]
    SEED["First-frame box from CLI or CSV"] --> INIT["Initialize template, camera reference, and Kalman state"]
    FRAME -->|First frame| INIT
    INIT --> STATE["Tracker state carried between frames"]
    FRAME -->|Later frames| CAMERA["Estimate camera motion"]
    FRAME -->|Later frames| TRACK["Search raw frame with NanoTrack"]
    STATE --> PREDICT["Predict target position in reference coordinates"]
    PREDICT -->|When search needs re-centering| TRACK
    TRACK -->|Candidate box and scores| GATE{"Accept measurement?"}
    CAMERA -->|Transform and success flag| GATE
    PREDICT -->|Predicted state| GATE
    GATE -->|Yes| CORRECT["Correct Kalman state with measured box"]
    GATE -->|No| ESTIMATE["Keep predicted center and freeze box size"]
    CORRECT --> OUTPUT["Map box center back to current frame"]
    ESTIMATE --> OUTPUT
    OUTPUT --> DISPLAY["Overlay box and status, then display"]
    FRAME --> DISPLAY
    CORRECT -->|Next frame| STATE
    ESTIMATE -->|Next frame| STATE
```

## Building blocks

| Block | What it does |
| --- | --- |
| Input and initialization | Reads the first frame and its starting box in `x y width height` pixel order. Seeds the NanoTrack appearance template and Kalman state, and uses the first frame as the camera reference. The player displays this frame directly. |
| [Video decoding](../src/nanotracker/video.py) | Supplies BGR frames and source FPS. `opencv` is the default. The Rockchip `mpp` backend decodes H.264 MP4 through GStreamer and uses `videoconvert` for BGR. `mpp-rga` requests BGR directly from the Rockchip decoder. |
| [Camera-motion estimation](../src/nanotracker/stabilization.py) | Tracks corners between consecutive grayscale frames using optical flow and fits rotation and translation with RANSAC. The accumulated transform maps box centers into first-frame coordinates. NanoTrack and the display use the original video frames. |
| [Kalman prediction](../src/nanotracker/kalman.py) | Advances the target motion model once per frame in camera-compensated coordinates. When the visual search needs re-centering, the wrapper maps the predicted center back to current-frame pixels. |
| [NanoTrack search](../src/nanotracker/tracker.py) | Crops a search region around the current tracker box. The backbone and head compare the crop with the stored template and produce a candidate box and confidence. Appearance scoring adds template similarity. Inference uses ONNX Runtime by default or RKNN with `--rknn-model-dir`. |
| [Measurement acceptance](../src/nanotracker/stabilized_tracker.py) | Corrects the filter when NanoTrack succeeds and template cosine similarity is at least `0.5`. After prediction-only frames, each candidate dimension must also be within a factor of `1.75` of its last confirmed value. Otherwise the filter uses the predicted center and freezes box size. |
| [Overlay and playback](../scripts/track_car1.py) | Draws the final box in source-frame pixels, with green for a corrected result and red for an estimate. The player shows tracking scores, measured output FPS, and camera-motion status. Playback follows source FPS by default. Press `q` or Escape to close. |

## When camera-motion estimation fails

The camera stabilizer reuses its last transform. The player defaults to
`--stabilization-failure use`, which lets NanoTrack run and allows a candidate
to correct the filter if it passes the usual checks. `skip` uses the Kalman
estimate and bypasses NanoTrack for that frame. `diagnostic` also runs a
read-only NanoTrack evaluation and draws its candidate in blue alongside the
Kalman estimate.

## Run the player

From the repository root, run the player with a bundled video and its annotation
CSV.

```bash
uv run python scripts/track_car1_stabilized_kalman.py \
  --video data/car1_30hz.mp4 \
  --annotations data/car1_30hz_annotations.csv
```

Use `--bbox X Y WIDTH HEIGHT` to supply the starting box directly. The CSV
option reads only its first data row. `--template-mode adaptive` enables
template updates, `--stabilization-features reuse` lets the stabilizer reuse
accepted optical-flow points, and `--playback-speed uncapped` removes playback
pacing. The player displays the result in an OpenCV window.

## Track frames from your own code

### Playback sequence

```mermaid
sequenceDiagram
    participant Player as Outer script
    participant Video as Video capture
    participant Tracker as StabilizedKalmanTracker

    Player->>Video: Open video and read first frame
    Video-->>Player: First BGR frame and source FPS
    Player->>Tracker: init(first_frame, bbox)
    Player->>Player: Display first frame

    loop Read and track subsequent frames
        Player->>Video: read()
        break End of video
            Video-->>Player: No more frames
        end
        Video-->>Player: Next BGR frame
        Player->>Tracker: update(frame, dt=1 / fps)
        Tracker-->>Player: TrackingResult with box and scores
        Player->>Player: Draw the result and display the frame
        Player->>Tracker: Read lost
        Tracker-->>Player: Loss timeout reached or still tracking
        break Loss timeout reached
            Note over Player: Stop before reading another frame
        end
    end

    Player->>Video: release()
    Player->>Player: Close display window
```

Import `StabilizedKalmanTracker` from the `nanotracker` library. The caller
supplies the first BGR frame and its starting box, then sends each subsequent
frame to `update()`. Results contain the box and tracking scores, including on
the frame that reaches the loss timeout.

```python
from nanotracker import NanoTrackORT, StabilizedKalmanTracker

tracker = StabilizedKalmanTracker(
    NanoTrackORT(
        backbone_path="models/nanotrack_backbone_sim.onnx",
        head_path="models/nanotrack_head_sim.onnx",
    ),
    loss_timeout=2.0,
)
tracker.init(first_frame, (x, y, width, height))

for frame in remaining_frames:
    result = tracker.update(frame, dt=1.0 / fps)
    print(result.bbox)
    if tracker.lost:
        break
```

Use paths to your model files when running outside the repository. For
prerecorded video, pass the source frame interval as `dt` so the timeout uses
video time even during uncapped playback. Omit `dt` to use elapsed wall-clock
time between updates. An accepted measurement resets the loss timer. Check
`tracker.lost` separately from `result.success`, which reports NanoTrack's
result and can be true when the Kalman filter rejects the measurement.

The CLI stops at end of input or after two consecutive seconds of prediction
by default. Set `--loss-timeout SECONDS` to change that interval. Library
callers can omit `loss_timeout` for unlimited prediction.
