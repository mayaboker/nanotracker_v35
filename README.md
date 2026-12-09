# NanoTracker

uv-managed Python library and NanoTrack model workspace.

See [ONNX model simplification](docs/onnx-model-simplification.md) for the
model preparation workflow and the verified project model files.

See [runtime appearance scoring](docs/runtime-appearance-scoring.md) for the
`NanoTrackORT` public interface and adaptive template behavior.

See [how NanoTracker updates one frame](docs/tracker-update.md) for the
tracking loop and flow diagram.

## VS Code tasks

Open the Command Palette with `Ctrl+Shift+P` or `Cmd+Shift+P`, choose
**Tasks: Run Task**, then select a task:

- **Render car1 annotations** — render the selected 10 Hz or 30 Hz annotation
  CSV over its video, with an optional display window.
- **Play car1 tracking** — run NanoTrack with fixed or adaptive template
  behavior on the selected video rate.
- **Play car1 Kalman** — run the 7-state Kalman filter using ground-truth
  boxes as measurements.
- **Play stabilized car1 Kalman** — stabilize the camera, use ground truth to
  correct Kalman, then render its box on the video.
- **Play stabilized car9 Kalman (10 Hz)** — run the same demo on car9 at 10 Hz.
- **Play stabilized NanoTrack Kalman** — choose car1, car9, car14, truck2, or truck4 at
  30 fps, or truck2, wakeboard1, or wakeboard4 at 10 fps. Choose the template mode.
  The task seeds tracking from the first annotation. Truck4 starts at
  original dataset frame 265.
- **Play stabilized NanoTrack Kalman (car1, choose rate)** — play car1 at 10 or
  30 fps with a selectable template mode.

The car1 playback tasks prompt for the video rate. Tracker tasks also prompt for
the template mode where applicable. Tasks run through `uv` from the workspace
root.

## Stabilized tracking from the command line

Pass a video and its first-frame bounding box as four pixel values in
`x y width height` order.

```bash
uv run python scripts/track_car1_stabilized_kalman.py \
  --video data/car14_30hz.mp4 --bbox 423 250 43 68 --template-mode adaptive
```

Use `--annotations path/to/annotations.csv` in place of `--bbox` to read
the first box from a CSV with `x`, `y`, `width`, and `height` columns.
Playback uses the video's frame rate. Press `q` or Escape to exit.

Choose a stabilization failure mode in **Play stabilized NanoTrack Kalman**,
or pass `--stabilization-failure` on the command line. `use` is the default and
allows normal tracking and correction with the last camera transform. `skip`
displays only the Kalman prediction. `diagnostic` also draws the NanoTrack
candidate in blue and reports its scores without committing tracker state.

To compare camera-motion feature selection, choose `fresh` or `reuse` in the
task, or pass `--stabilization-features reuse` on the command line. The
overlay shows per-frame stabilization time and whether it used fresh or
cached points.
