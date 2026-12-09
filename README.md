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
- **Play stabilized NanoTrack Kalman** — combine NanoTrack, camera-motion
  compensation, and Kalman estimation. The template mode and video rate are
  selectable.

The car1 playback tasks prompt for the video rate. Tracker tasks also prompt for
the template mode where applicable. Tasks run through `uv` from the workspace
root.
