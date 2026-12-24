"""Play an MP4, select a target, and export the tracked segment."""

from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event
import time
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
import numpy as np

from nanotracker import NanoTrackORT, StabilizedKalmanTracker
from nanotracker.video import open_video

ROOT = Path(__file__).resolve().parents[1]
TRACKING_FPS = 30
FRAME_INTERVAL = 1 / TRACKING_FPS
Box = tuple[int, int, int, int]
Seed = tuple[int, Box]


def make_tracker() -> StabilizedKalmanTracker:
    """Build a fresh stabilized tracker for the selected target."""
    return StabilizedKalmanTracker(
        NanoTrackORT(
            str(ROOT / "models/nanotrack_backbone_sim.onnx"),
            str(ROOT / "models/nanotrack_head_sim.onnx"),
            appearance_scoring=True,
            template_update_mode="adaptive",
        ),
        template_threshold=0.5,
        stabilization_failure="use",
    )


def selection_box(
    start: tuple[int, int],
    end: tuple[int, int],
    bounds: Box,
    source_size: tuple[int, int],
) -> Box:
    """Convert a canvas drag into a clipped source-pixel box."""
    left, top, width, height = bounds
    source_width, source_height = source_size
    xs = sorted(round(min(width, max(0, x - left)) * source_width / width)
                for x in (start[0], end[0]))
    ys = sorted(round(min(height, max(0, y - top)) * source_height / height)
                for y in (start[1], end[1]))
    return xs[0], ys[0], xs[1] - xs[0], ys[1] - ys[0]


def overlay(frame: np.ndarray, bbox, success: bool) -> np.ndarray:
    """Draw a tracking result on a copy of the source frame."""
    output = frame.copy()
    x, y, width, height = bbox
    cv2.rectangle(
        output, (round(x), round(y)), (round(x + width - 1), round(y + height - 1)),
        (0, 255, 0) if success else (0, 0, 255), 2,
    )
    return output


def draw_metrics(
    frame: np.ndarray, score: float | None, fps: float | None
) -> None:
    """Draw the tracking score and frame rate inside the video image."""
    score_text = "--" if score is None else f"{score:.3f}"
    fps_text = "--" if fps is None else f"{fps:.1f}"
    label = f"Score {score_text}  |  FPS {fps_text}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    height, width = frame.shape[:2]
    (text_width, text_height), _ = cv2.getTextSize(label, font, 0.6, 1)
    scale = 0.6 * min(
        1, max(1, width - 12) / text_width, max(1, height - 12) / text_height
    )
    origin = (6, max(1, height - 8))
    cv2.putText(frame, label, origin, font, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, label, origin, font, scale, (255, 255, 255), 1, cv2.LINE_AA)


def export_video(
    source: Path,
    destination: Path,
    seed: Seed,
    cancel: Event,
    progress: Callable[[int], None],
) -> bool:
    """Render the seed frame through EOF and publish the finished MP4."""
    if destination.resolve() == source.resolve() or (
        destination.exists() and destination.samefile(source)
    ):
        raise ValueError("Choose a destination other than the source video.")
    capture = open_video(source)
    writer = None
    temporary = None
    try:
        start, bbox = seed
        tracker = make_tracker()
        written = 0
        for index in range(start + 1):
            if cancel.is_set():
                return False
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("Could not read the selected source frame.")
        tracker.init(frame, bbox)
        height, width = frame.shape[:2]
        with NamedTemporaryFile(dir=destination.parent, suffix=".mp4", delete=False) as handle:
            temporary = Path(handle.name)
        # MPEG-4 encoding requires even dimensions. Pad odd edges instead of cropping.
        writer = cv2.VideoWriter(
            str(temporary), cv2.VideoWriter_fourcc(*"mp4v"),
            TRACKING_FPS, (width + width % 2, height + height % 2),
        )
        if not writer.isOpened():
            raise RuntimeError("Could not open the MP4 encoder.")
        success = True
        score = None
        while not cancel.is_set():
            rendered = overlay(frame, bbox, success)
            draw_metrics(rendered, score, TRACKING_FPS)
            if height % 2 or width % 2:
                rendered = cv2.copyMakeBorder(
                    rendered, 0, height % 2, 0, width % 2, cv2.BORDER_REPLICATE,
                )
            writer.write(rendered)
            written += 1
            progress(written)
            ok, frame = capture.read()
            if not ok:
                break
            if frame.shape[:2] != (height, width):
                raise RuntimeError("Video dimensions changed during export.")
            result = tracker.update(frame, dt=FRAME_INTERVAL)
            bbox, success = result.bbox, not tracker.used_estimation
            score = result.score.combined_score
        writer.release()
        if cancel.is_set():
            return False
        verification = open_video(temporary)
        try:
            if not verification.read()[0]:
                raise RuntimeError("The exported MP4 could not be decoded.")
        finally:
            verification.release()
        if cancel.is_set():
            return False
        temporary.replace(destination)
        return True
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class TrackingPlayer:
    """Coordinate desktop playback, target selection, and export."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.source = None
        self.capture = None
        self.frame = None
        self.frame_index = 0
        self.eof = False
        self.timer = None
        self.tracker = None
        self.seed = None
        self.result = None
        self.frame_times: deque[float] = deque(maxlen=13)
        self.score = None
        self.box = None
        self.selecting = False
        self.drag = None
        self.bounds = (0, 0, 1, 1)
        self.export = None
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.preview_executor = ThreadPoolExecutor(max_workers=1)
        self.next_frame = None
        self.next_result = None
        self.cancel = Event()
        self.written = 0
        self.closing = False
        root.title("Stabilized NanoTrack Kalman MP4 Player")
        root.geometry("1000x650")
        controls = tk.Frame(root)
        controls.pack(fill="x")
        self.buttons = {}
        for label, action in (
            ("Open MP4", self.open),
            ("Play", self.toggle),
            ("Stop", self.stop),
            ("Select Box", self.select),
            ("Save MP4", self.save),
            ("Cancel Export", self.cancel.set),
        ):
            button = tk.Button(controls, text=label, command=action)
            button.pack(side="left")
            self.buttons[label] = button
        self.status = tk.StringVar(value="Open an MP4 to begin.")
        tk.Label(root, textvariable=self.status, anchor="w").pack(side="bottom", fill="x")
        self.canvas = tk.Canvas(root, background="black", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.image = tk.PhotoImage(master=root)
        self.image_item = self.canvas.create_image(0, 0, image=self.image, anchor="nw")
        self.canvas.bind("<Configure>", self.resize)
        self.canvas.bind("<ButtonPress-1>", self.begin_drag)
        self.canvas.bind("<B1-Motion>", self.move_drag)
        self.canvas.bind("<ButtonRelease-1>", self.finish_drag)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.controls()

    def controls(self) -> None:
        """Enable actions for the current playback or export state."""
        idle = self.export is None
        loaded = idle and self.frame is not None
        enabled = {
            "Open MP4": idle,
            "Play": self.frame is not None and not self.selecting and not self.eof,
            "Stop": loaded,
            "Select Box": loaded,
            "Save MP4": loaded and self.seed is not None,
            "Cancel Export": not idle and not self.cancel.is_set(),
        }
        for label, button in self.buttons.items():
            button.configure(state="normal" if enabled[label] else "disabled")
        self.buttons["Play"].configure(text="Pause" if self.timer is not None else "Play")

    def load(self, path: Path) -> None:
        """Replace the clip only after successfully decoding its first frame."""
        capture = open_video(path)
        try:
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("Could not read the first frame.")
        except Exception:
            capture.release()
            raise
        if self.capture is not None:
            self.capture.release()
        self.capture, self.source = capture, path
        self.next_frame = self.next_result = None
        self.frame, self.frame_index, self.eof = frame, 0, False
        self.tracker = self.seed = self.result = self.box = self.drag = None
        self.score = None
        self.frame_times.clear()
        self.selecting = False
        self.show_frame()
        self.controls()

    def open(self) -> None:
        self.pause()
        path = filedialog.askopenfilename(filetypes=[("MP4 videos", "*.mp4")])
        if path:
            self.load_or_report(Path(path))

    def stop(self) -> None:
        self.pause()
        self.load_or_report(self.source)

    def load_or_report(self, path: Path) -> None:
        try:
            self.load(path)
        except (OSError, RuntimeError, ValueError, cv2.error) as error:
            messagebox.showerror("Open MP4", str(error))

    def pause(self) -> None:
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None
        self.frame_times.clear()
        self.controls()

    def toggle(self) -> None:
        if self.timer is not None:
            self.pause()
        else:
            self.schedule(time.monotonic() + FRAME_INTERVAL)
            self.controls()

    def schedule(self, deadline: float) -> None:
        delay = max(1, round((deadline - time.monotonic()) * 1000))
        self.timer = self.root.after(delay, self.advance, deadline)

    def prepare_next_frame(self) -> None:
        """Start tracking one decoded frame ahead of the display."""
        if self.next_frame is None:
            _, self.next_frame = self.capture.read()
        if (
            self.next_frame is not None
            and self.tracker is not None
            and self.next_result is None
        ):
            self.next_result = self.preview_executor.submit(
                self.tracker.update, self.next_frame, dt=FRAME_INTERVAL
            )

    def advance(self, deadline: float) -> None:
        """Decode and track one frame, pacing playback without frame skips."""
        self.timer = None
        try:
            self.prepare_next_frame()
            if self.next_frame is None:
                self.eof = True
                self.status.set("End of video.")
                self.pause()
                return
            self.frame, self.next_frame = self.next_frame, None
            self.frame_index += 1
            self.box = None
            if self.next_result is not None:
                future, self.next_result = self.next_result, None
                result = future.result()
                self.result = (result.bbox, not self.tracker.used_estimation)
                self.score = result.score.combined_score
            self.prepare_next_frame()
            self.show_frame()
            self.frame_times.append(time.monotonic())
        except Exception as error:
            self.pause()
            messagebox.showerror("Playback", str(error))
            return
        # Keep the 30 Hz clock through brief overruns without building a backlog.
        self.schedule(max(deadline + FRAME_INTERVAL, time.monotonic() - FRAME_INTERVAL))

    def preview_fps(self) -> float | None:
        """Return measured preview FPS once two frames have advanced."""
        if len(self.frame_times) > 1:
            elapsed = self.frame_times[-1] - self.frame_times[0]
            if elapsed > 0:
                return (len(self.frame_times) - 1) / elapsed
        return None

    def resize(self, _event) -> None:
        if self.frame is not None:
            self.drag = None
            self.draw()

    def show_frame(self) -> None:
        self.draw()
        seconds = self.frame_index * FRAME_INTERVAL
        if self.export is not None:
            return
        self.status.set(f"{self.source.name}   ·   Frame {self.frame_index + 1}   ·   {seconds:.2f} s")

    def draw(self) -> None:
        frame = self.frame
        if self.box is not None:
            frame = overlay(frame, self.box, True)
        elif self.result is not None and not self.selecting:
            frame = overlay(frame, *self.result)
        height, width = frame.shape[:2]
        canvas_width, canvas_height = self.canvas.winfo_width(), self.canvas.winfo_height()
        scale = min(
            canvas_width / width, canvas_height / height, 640 / width, 360 / height
        )
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        left, top = (canvas_width - size[0]) // 2, (canvas_height - size[1]) // 2
        self.bounds = (left, top, *size)
        preview = cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)
        draw_metrics(preview, self.score, self.preview_fps())
        ok, encoded = cv2.imencode(".ppm", preview)
        if not ok:
            raise RuntimeError("Could not render the preview frame.")
        if (self.image.width(), self.image.height()) != size:
            self.image.configure(width=size[0], height=size[1])
        self.image.configure(data=encoded.tobytes(), format="PPM")
        self.canvas.coords(self.image_item, left, top)
        self.canvas.delete("drag")

    def select(self) -> None:
        self.pause()
        self.selecting = True
        self.box = self.drag = None
        self.draw()
        self.status.set("Drag a box around the target on this frame.")
        self.controls()

    def begin_drag(self, event) -> None:
        left, top, width, height = self.bounds
        if self.selecting and left <= event.x < left + width and top <= event.y < top + height:
            self.drag = (event.x, event.y)
            self.box = None
            self.draw()
            self.controls()

    def move_drag(self, event) -> None:
        if self.drag is not None:
            left, top, width, height = self.bounds
            x = min(left + width, max(left, event.x))
            y = min(top + height, max(top, event.y))
            self.canvas.delete("drag")
            self.canvas.create_rectangle(*self.drag, x, y, outline="lime", tags="drag")

    def finish_drag(self, event) -> None:
        if self.drag is None:
            return
        height, width = self.frame.shape[:2]
        box = selection_box(self.drag, (event.x, event.y), self.bounds, (width, height))
        self.drag = None
        if box[2] > 0 and box[3] > 0:
            self.box = box
            self.selecting = False
            self.start()
            return
        self.draw()
        self.controls()

    def start(self) -> None:
        self.pause()
        try:
            tracker = make_tracker()
            tracker.init(self.frame, self.box)
        except Exception as error:
            messagebox.showerror("Start Tracking", str(error))
            return
        self.tracker = tracker
        self.next_result = None
        self.seed = (self.frame_index, self.box)
        self.result = (self.box, True)
        self.score = None
        self.box = None
        self.show_frame()
        if not self.eof:
            self.toggle()
        destination = self.source.with_name(f"{self.source.stem}_tracked.mp4")
        suffix = 2
        while destination.exists():
            destination = self.source.with_name(f"{self.source.stem}_tracked_{suffix}.mp4")
            suffix += 1
        self.begin_export(destination)

    def save(self) -> None:
        self.pause()
        path = filedialog.asksaveasfilename(
            defaultextension=".mp4", filetypes=[("MP4 videos", "*.mp4")],
            initialfile=f"{self.source.stem}_tracked.mp4",
        )
        if not path:
            return
        self.begin_export(Path(path))

    def begin_export(self, destination: Path) -> None:
        self.cancel.clear()
        self.written = 0
        self.export = self.executor.submit(
            export_video, self.source, destination, self.seed, self.cancel,
            self.record_progress,
        )
        self.controls()
        self.poll_export(destination)

    def record_progress(self, frames: int) -> None:
        """Store worker progress for the UI thread to display."""
        self.written = frames

    def poll_export(self, destination: Path) -> None:
        if not self.export.done():
            status = "Cancelling export…" if self.cancel.is_set() else f"Exporting… {self.written} frames"
            self.status.set(status)
            self.controls()
            self.root.after(100, self.poll_export, destination)
            return
        future, self.export = self.export, None
        if self.closing:
            self.close()
            return
        try:
            saved = future.result()
            self.status.set(f"Saved {destination}" if saved else "Export cancelled.")
        except Exception as error:
            self.status.set("Export failed. Choose Save MP4 to select another destination.")
            messagebox.showerror("Save MP4", str(error))
        self.controls()

    def close(self) -> None:
        self.pause()
        if self.export is not None:
            self.closing = True
            self.cancel.set()
            return
        if self.capture is not None:
            self.capture.release()
        self.executor.shutdown(wait=False)
        self.preview_executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def main() -> None:
    """Open the interactive player and its MP4 picker."""
    cv2.setNumThreads(2)
    root = tk.Tk()
    player = TrackingPlayer(root)
    root.after_idle(player.open)
    root.mainloop()


if __name__ == "__main__":
    main()
