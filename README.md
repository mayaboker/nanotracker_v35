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
- **Play car1 RKNN on Radxa (30 Hz)** — run the deployed tracker on the board
  and forward its GUI to the local X display via SSH.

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
The CLI defaults to the video's frame rate. Pass `--playback-speed uncapped`
to process and display frames as fast as possible. The VS Code task defaults
to uncapped. Press `q` or Escape to exit.

Choose a stabilization failure mode in **Play stabilized NanoTrack Kalman**,
or pass `--stabilization-failure` on the command line. `use` is the default and
allows normal tracking and correction with the last camera transform. `skip`
displays only the Kalman prediction. `diagnostic` also draws the NanoTrack
candidate in blue and reports its scores without committing tracker state.

To compare camera-motion feature selection, choose `fresh` or `reuse` in the
task, or pass `--stabilization-features reuse` on the command line. The
overlay shows per-frame stabilization time and whether it used fresh or
cached points.

## RK3588 headless benchmark

The Rockchip backend uses RKNNLite for the two NanoTrack backbones and the
tracking head. Camera motion compensation, appearance scoring, and Kalman
filtering run on the CPU. The host conversion uses RKNN Toolkit2 2.3.2 and
exports FP16 models for the RK3588.

```bash
python scripts/convert_nanotrack_rknn.py
```

On the board, use a Python environment with RKNN Toolkit Lite2, NumPy, and
OpenCV. Run from the deployed project directory with the models in
`models/rknn`. Set `--playback-speed realtime` to pace frames at the video
rate or `uncapped` to measure maximum headless throughput.

```bash
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python scripts/benchmark_nanotrack_rknn.py \
  --video data/car1_30hz.mp4 --annotations data/car1_30hz_annotations.csv \
  --playback-speed uncapped
```

Both modes process every frame using the source frame interval. The JSON
summary scores annotated frames after initialization and reports achieved FPS,
processing latency, box IoU, and center error. In paced mode, it also counts
frames that completed after their scheduled deadline.

To compare video decoding backends, add `--video-backend mpp` for MPP
hardware decode with CPU color conversion, or `--video-backend mpp-rga` to
use RGA for conversion. Both options require PyGObject and the GStreamer
Gst/GstVideo typelibs in the selected Python environment, plus the board's
`mppvideodec` plugin. The RGA path requires the decoder's built-in RGA BGR output. The default
`opencv` path works without those dependencies. These options also work
with the RKNN GUI player.

On the board, run three trials per backend in each playback mode. Record
the JSON output from each run, keeping the CPU thread settings and video fixed.

```bash
for speed in realtime uncapped; do
  for order in "opencv mpp mpp-rga" "mpp mpp-rga opencv" "mpp-rga opencv mpp"; do
    for backend in $order; do
      PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python scripts/benchmark_nanotrack_rknn.py \
        --video data/car1_30hz.mp4 --annotations data/car1_30hz_annotations.csv \
        --playback-speed "$speed" --video-backend "$backend"
    done
  done
done
```

Compare process CPU milliseconds per frame in paced mode, then compare
throughput and p95 latency in uncapped mode. Each run should decode 877
frames, track 876, and score 809 labeled frames.

### Dedicated ROCK 5B MPP+RGA deployment

From the project root, deploy the FP16 models, headless player, and annotated
car1 clip to a separate directory on the board.

```bash
deploy/rock5b/deploy-mpp-rga.sh radxa@10.0.0.58
ssh radxa@10.0.0.58
cd ~/projects/nanotracker_v35_mpp_rga
deploy/rock5b/run-mpp-rga.sh realtime
deploy/rock5b/run-mpp-rga.sh uncapped
```

The launcher selects MPP hardware decoding, the decoder's built-in RGA BGR
conversion, and RKNN inference. It defaults to the board's existing
`~/projects/nanotracker/.venv/bin/python`. Set `RADXA_PYTHON` to use a
different Python 3.11 environment with RKNNLite, NumPy, and OpenCV. The board
also needs the system PyGObject bindings and Rockchip GStreamer plugin.

## Track an MP4 interactively

Run **Track an MP4 interactively** from VS Code's **Tasks: Run Task** menu,
or start the player from the repository root:

```sh
uv run python scripts/track_video.py
```

The player uses camera stabilization, Kalman-guided NanoTrack, and adaptive
template updates. Preview, tracking, and export run at 30 Hz. Each source frame
is processed once, so clips recorded at other frame rates change duration.

The player requires a desktop session and Python with Tkinter. Choose an MP4,
then use **Play** and **Pause** to find the frame where tracking should begin.
**Stop** returns to the first frame and clears the target. Choose **Select Box**,
and drag around the target. Releasing the box starts tracking and automatically
exports a silent clip from the selected frame through the end of the source.
The clip is saved beside the source as `<name>_tracked.mp4`, with a numbered
suffix if that name already exists.

Use **Save MP4** to export a copy to a destination you choose.
The video overlay shows the combined tracking score and measured FPS in the
preview. Saved MP4s show the combined tracking score and the encoded frame
rate of 30 FPS.
