# Stabilized NanoTrack playback

In VS Code, select **Tasks: Run Task** and then **Play stabilized NanoTrack Kalman**.
Choose a video and frame rate. The task loads the matching annotation CSV and uses
adaptive template updates by default. Press `q` or Escape to exit playback.

## Command-line usage

Run these examples from the repository root.

`play_stabilized_tracker.py` takes a video path and tracks at the video's reported frame rate. It compensates the search center for camera motion and uses accepted visual measurements to correct the Kalman prediction. The overlay identifies corrected and prediction-only frames.

Supply `--video` and exactly one way to initialize the target. With `--annotations`, only the first CSV row supplies the starting box, using the columns `x`, `y`, `width`, and `height`.

```bash
uv run python scripts/play_stabilized_tracker.py \
  --video data/car1_30hz.mp4 --annotations data/car1_30hz_annotations.csv
```

With `--bbox`, supply the top-left x and y coordinates followed by width and height, all in first-frame pixels. Both input modes accept `--template-mode adaptive` (default) or `--template-mode fixed`.

```bash
uv run python scripts/play_stabilized_tracker.py \
  --video data/car14_30hz.mp4 --bbox 423 250 43 68 --template-mode fixed
```

## Interactive playback and target selection

Choose **Tasks: Run Task → Interactive tracker** in VS Code, or run `uv run python scripts/interactive_tracker.py` to choose a video in a desktop file picker. You can also open a file directly with `--video data/car1_30hz.mp4`. The video opens paused on frame 1 and needs no annotations.

| Button | Shortcut | Action |
| --- | --- | --- |
| Play / Pause | Space | Resume or pause on the displayed frame. |
| Stop | S | Pause and clear the target on the current frame. |
| Restart | R | Return to frame 1, paused, with the target cleared. |
| Previous frame / Next frame | `,` / `.` | Step one frame and pause. Backward steps during tracking rebuild the filter from the selected frame. |
| Select bbox | B | Pause and drag a box directly on the video. Drag again to adjust it. |
| Start tracking | Enter | Confirm the selected box and resume tracking. Press C or Escape to cancel selection. |

Close the window or press Q to exit.

The interactive player shows the frame number, video time, source FPS, box coordinates
in source pixels, and the current frame's tracking scores. A dash marks an unavailable
measurement. The box legend uses yellow for a selection in progress, blue for the
initial target, green for a Kalman correction, and red for a prediction-only frame.

### Check stabilization accuracy

Click **Check stabilization** and mark a stationary background landmark outside
the target box. The player advances one frame and pauses. Click the same landmark
again. A cyan cross shows the predicted position, a magenta dot shows your mark,
and the line between them shows the residual alignment error.

Compare **Uncompensated** displacement with **Residual**, both in original video
pixels. A smaller residual means the homography improved alignment at that point.
Rejected estimates use the identity fallback. Repeat across the video to see the
accepted count and median residual for accepted checks in this session. You can
run a check before selecting a target. Press Escape to cancel an unfinished check.
