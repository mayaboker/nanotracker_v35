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
