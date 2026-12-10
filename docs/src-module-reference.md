# NanoTracker source module reference

The `src/nanotracker/` package contains the reusable tracking library. The
scripts under `scripts/` supply videos, select backends, and display or
benchmark results.

## Files and usage

| File | What it does | Where it is used |
| --- | --- | --- |
| [`__init__.py`](../src/nanotracker/__init__.py) | Defines the package-level API, including `NanoTrackORT`, `StabilizedKalmanTracker`, and the result types. | Loaded when scripts, tests, or library callers import `nanotracker`. |
| [`tracker.py`](../src/nanotracker/tracker.py) | Implements NanoTrack V3. Initializes from a frame and box, searches later frames, and returns a candidate box and scores. | Used directly by [`track_car1.py`](../scripts/track_car1.py) and as the visual tracker inside `StabilizedKalmanTracker`. |
| [`stabilized_tracker.py`](../src/nanotracker/stabilized_tracker.py) | Combines NanoTrack measurements, camera-motion compensation, and Kalman predictions. Exposes `init()`, `update()`, and `lost` for frame-by-frame tracking. | Used by the [stabilized player](../scripts/track_car1_stabilized_kalman.py) and the [RKNN benchmark](../scripts/benchmark_nanotrack_rknn.py). |
| [`stabilization.py`](../src/nanotracker/stabilization.py) | Estimates camera motion from feature points and accumulates a transform into first-frame coordinates. | `StabilizedKalmanTracker` uses the transform for box centers. The [stabilized Kalman demo](../scripts/stabilized_kalman_car1.py) uses the stabilizer separately. |
| [`kalman.py`](../src/nanotracker/kalman.py) | Implements the single-box OC-SORT-style Kalman filter. Predicts motion and corrects it when a measurement is accepted. | Used by `StabilizedKalmanTracker` and the [standalone Kalman demo](../scripts/kalman_car1.py). |
| [`scoring.py`](../src/nanotracker/scoring.py) | Defines `BBox`, `TrackingScore`, and `TrackingResult`, along with embedding normalization and cosine similarity. | Both trackers use its result types. `_appearance.py` uses its similarity helpers. |
| [`_appearance.py`](../src/nanotracker/_appearance.py) | Stores appearance templates for a target and implements template scoring and adaptation. | Internal dependency of `NanoTrackORT`. |
| [`_geometry.py`](../src/nanotracker/_geometry.py) | Validates frames, crops and prepares model inputs, and converts model predictions to image-space boxes. | Internal dependency of `NanoTrackORT`. `StabilizedKalmanTracker` also uses its frame validation. |
| [`_inference.py`](../src/nanotracker/_inference.py) | Defines the inference backend interface and implements ONNX Runtime sessions and tensor bindings. | `NanoTrackORT` uses it for default ONNX inference or to accept an injected backend. |
| [`rknn.py`](../src/nanotracker/rknn.py) | Implements NanoTrack inference on the Rockchip RK3588 NPU. | **Optional.** Used by the stabilized player when `--rknn-model-dir` is supplied and by the RKNN benchmark. |
| [`video.py`](../src/nanotracker/video.py) | Opens a video and provides decoded BGR frames and source FPS through OpenCV or the Rockchip MPP backends. | Used by the stabilized player and RKNN benchmark. |
| [`py.typed`](../src/nanotracker/py.typed) | Marks the installed package as providing inline type information. | **No runtime usage.** Included in the wheel for Python type checkers. |

**Unused files:** No Python module under `src/` lacks a repository usage.
This is a file-level inventory based on imports and call sites. Individual
functions may have different usage.

For the order in which these modules process frames, see the
[video pipeline and sequence diagrams](stabilized-kalman-video-pipeline.md).

## File usage check

All 12 files under `src/nanotracker/` have a use. No files were removed.

| File | Used by or for |
| --- | --- |
| `__init__.py` | Exposes the public API when scripts and tests import `nanotracker`. |
| `_appearance.py` | Stores and scores appearance templates for `NanoTrackORT`. |
| `_geometry.py` | Handles crops, box geometry, and frame validation for both trackers. |
| `_inference.py` | Provides the inference interface and default ONNX backend for `NanoTrackORT`. |
| `kalman.py` | Predicts and corrects boxes in the stabilized tracker and Kalman demos. |
| `py.typed` | Marks the installed package as typed. Verified in the built wheel. |
| `rknn.py` | Provides optional Rockchip inference for the stabilized player and RKNN benchmark. |
| `scoring.py` | Provides result types and similarity functions used by both trackers. |
| `stabilization.py` | Estimates camera motion for the stabilized tracker and demo. |
| `stabilized_tracker.py` | Runs frame-by-frame tracking for the stabilized player and RKNN benchmark. |
| `tracker.py` | Runs NanoTrack in the standalone player and inside the stabilized tracker. |
| `video.py` | Decodes frames for the stabilized player and RKNN benchmark. |
