# NanoTracker

uv-managed Python library and NanoTrack model workspace.

Tracker defaults are grouped by category in [tracking parameters](src/nanotracker/_parameters.py).

See [ONNX model simplification](docs/onnx-model-simplification.md) for the
model preparation workflow and the verified project model files.

See [runtime appearance scoring](docs/runtime-appearance-scoring.md) for the
`NanoTrackORT` public interface and adaptive template behavior.

See [how NanoTracker updates one frame](docs/tracker-update.md) for the
tracking loop and flow diagram.

## VS Code playback

Choose **Tasks: Run Task** in the Command Palette and select **Play stabilized
NanoTrack Kalman**. Choose a video and frame rate. The task reads the first
annotation to initialize tracking and uses adaptive template updates by default.

## Stabilized tracking from the command line

Pass a video and its first-frame bounding box as four pixel values in
`x y width height` order.

```bash
uv run python scripts/play_stabilized_tracker.py \
  --video data/car14_30hz.mp4 --bbox 423 250 43 68 --template-mode adaptive
```

Use `--annotations path/to/annotations.csv` in place of `--bbox` to read
the first box from a CSV with `x`, `y`, `width`, and `height` columns.
Playback uses the video's frame rate. Press `q` or Escape to exit.
