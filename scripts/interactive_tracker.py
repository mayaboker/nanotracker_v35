"""Browse a video and start stabilized tracking from a selected frame."""

import argparse
import math
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

from nanotracker import BBox, CameraStabilizer, NanoTrackORT, StabilizedKalmanTracker


BOX_COLORS = {
    "Selecting target": "#ffd54f",
    "Initial target": "#56b4e9",
    "Kalman corrected": "#32cd64",
    "Prediction only": "#ff655b",
}


def choose_video() -> Path | None:
    """Open a native file picker and return the selected video."""
    from tkinter import Tk, filedialog

    root = Tk()
    root.withdraw()
    try:
        filename = filedialog.askopenfilename(
            title="Open video",
            filetypes=[("Videos", "*.mp4 *.avi *.mov *.mkv *.webm *.m4v"), ("All files", "*")],
        )
        return Path(filename) if filename else None
    finally:
        root.destroy()


class VideoSession:
    """Keep the decoded frame and forward-only tracker on the same timeline."""

    def __init__(self, capture: cv2.VideoCapture) -> None:
        self.capture = capture
        self.fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("The video has no usable frame rate")
        self.tracker = None
        self.seed: tuple[int, BBox] | None = None
        self.box: BBox | None = None
        self.index = 0
        ok, self.frame = capture.read()
        if not ok:
            raise ValueError("Could not read the first video frame")

    def select(self, box: BBox) -> None:
        if self.tracker is None:
            self.tracker = StabilizedKalmanTracker(NanoTrackORT())
        self.tracker.init(self.frame, box)
        self.seed = (self.index, box)
        self.box = box

    def advance(self) -> bool:
        ok, frame = self.capture.read()
        if not ok:
            return False
        self.index += 1
        self.frame = frame
        if self.seed and self.index == self.seed[0]:
            self.select(self.seed[1])
        elif self.box is not None:
            self.box = self.tracker.update(frame, dt=1 / self.fps).bbox
        return True

    def seek(self, target: int) -> None:
        """Rebuild tracker state from the seed when stepping backward."""
        start = self.seed[0] if self.seed and target >= self.seed[0] else target
        if not self.capture.set(cv2.CAP_PROP_POS_FRAMES, start):
            raise ValueError("Could not seek in this video")
        self.index = start - 1
        self.box = None
        while self.index < target:
            if not self.advance():
                raise ValueError(f"Could not decode frame {target + 1}")

    def restart(self) -> None:
        self.seed = None
        self.seek(0)


def show_player(path: Path, session: VideoSession) -> None:
    """Show the video and route toolbar buttons and shortcuts to the same actions."""
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title(f"Interactive tracker | {path.name}")
    height, width = session.frame.shape[:2]
    scale = min(1, root.winfo_screenwidth() * 0.9 / width,
                root.winfo_screenheight() * 0.75 / height)
    canvas = tk.Canvas(root, width=round(width * scale), height=round(height * scale),
                       background="black", highlightthickness=0)
    canvas.pack(fill="both", expand=True)
    toolbar = ttk.Frame(root, padding=6)
    toolbar.pack(fill="x")
    status = tk.StringVar()
    ttk.Label(root, textvariable=status, padding=(8, 4)).pack(anchor="w")

    telemetry = tk.StringVar()
    ttk.Label(root, textvariable=telemetry, padding=(8, 2)).pack(anchor="w")
    legend = ttk.Frame(root, padding=(8, 4))
    legend.pack(anchor="w")
    ttk.Label(legend, text="Box colors").pack(side="left", padx=(0, 6))
    for label, color in BOX_COLORS.items():
        swatch = tk.Canvas(legend, width=16, height=12, background="black", highlightthickness=0)
        swatch.create_rectangle(2, 2, 14, 10, outline=color, width=2)
        swatch.pack(side="left")
        ttk.Label(legend, text=label).pack(side="left", padx=(3, 12))

    check_bar = ttk.Frame(root, padding=(8, 4))
    check_bar.pack(fill="x")
    check_message = tk.StringVar()
    samples = []
    # The two clicks are stored in source pixels, independent of window size.
    checking = False
    landmark = prediction = observed = None
    accepted = False

    timer = None
    ended = False
    selecting = False
    start = None
    candidate = None
    image = None
    origin = (0, 0)
    size = (width, height)

    def draw(event=None):
        nonlocal image, origin, size
        cw, ch = canvas.winfo_width(), canvas.winfo_height()
        ratio = min(cw / width, ch / height)
        size = (max(1, round(width * ratio)), max(1, round(height * ratio)))
        ox, oy = origin = ((cw - size[0]) // 2, (ch - size[1]) // 2)
        pixels = cv2.resize(session.frame, size)
        image = tk.PhotoImage(data=cv2.imencode(".ppm", pixels)[1].tobytes(), format="PPM")
        canvas.delete("all")
        canvas.create_image(ox, oy, anchor="nw", image=image)
        box = candidate if selecting else session.box
        box_state = "No target"
        score = None
        if selecting:
            box_state = "Selecting target"
        elif session.box is not None:
            if session.index == session.seed[0]:
                box_state = "Initial target"
            else:
                box_state = "Prediction only" if session.tracker.used_estimation else "Kalman corrected"
                score = session.tracker.last_score
        if box:
            x, y, w, h = box
            sx, sy = size[0] / width, size[1] / height
            canvas.create_rectangle(ox+x*sx, oy+y*sy, ox+(x+w)*sx, oy+(y+h)*sy,
                                    outline=BOX_COLORS[box_state], width=2)
        if prediction is not None and observed is not None:
            sx, sy = size[0] / width, size[1] / height
            px, py = ox + prediction[0] * sx, oy + prediction[1] * sy
            ax, ay = ox + observed[0] * sx, oy + observed[1] * sy
            canvas.create_line(px, py, ax, ay, fill="white", width=2)
            canvas.create_line(px-6, py, px+6, py, fill="cyan", width=2)
            canvas.create_line(px, py-6, px, py+6, fill="cyan", width=2)
            canvas.create_oval(ax-4, ay-4, ax+4, ay+4, fill="magenta", outline="white")
        state = "End of video" if ended else "Paused" if timer is None else "Playing"
        if selecting:
            state = "Drag a box, then click Start tracking or press Enter"
        status.set(f"Frame {session.index + 1}   •   {session.index / session.fps:.2f} s"
                   f"   •   Source {session.fps:g} fps   •   {state}")
        geometry = "—" if box is None else ", ".join(f"{value:.0f}" for value in box)
        score_values = [
            ("Classifier", score.classifier_confidence if score else None),
            ("Reference similarity", score.reference_similarity if score else None),
            ("Template similarity", score.template_similarity if score else None),
            ("Combined", score.combined_score if score else None),
        ]
        scores = "    ".join(
            f"{label}: {value:.3f}" if value is not None else f"{label}: —"
            for label, value in score_values
        )
        updated = ("yes" if score.template_updated else "no") if score else "—"
        telemetry.set(f"{box_state}    Box (x, y, width, height): {geometry} px"
                      f"\n{scores}    Template updated: {updated}")
        confirm_button.state(["!disabled"] if selecting and candidate else ["disabled"])

    def pause():
        nonlocal timer
        if timer is not None:
            root.after_cancel(timer)
            timer = None
        draw()

    def tick():
        nonlocal timer, ended
        timer = None
        began = monotonic()
        ended = not session.advance()
        if not ended:
            delay = max(1, round(1000 * (1 / session.fps - (monotonic() - began))))
            timer = root.after(delay, tick)
        draw()

    def resume():
        nonlocal timer
        if checking:
            return
        if not selecting and not ended and timer is None:
            clear_check()
            timer = root.after(max(1, round(1000 / session.fps)), tick)
            draw()

    def clear_check():
        nonlocal checking, landmark, prediction, observed
        checking = False
        landmark = prediction = observed = None
        check_message.set("")
        canvas.configure(cursor="")

    def begin_check():
        nonlocal checking
        pause()
        cancel_selection()
        if ended:
            check_message.set("Step back to check a pair of frames.")
            return
        checking = True
        canvas.configure(cursor="crosshair")
        check_message.set("Click a stationary background landmark outside the target.")

    def mark_landmark(event):
        nonlocal checking, landmark, prediction, observed, accepted, ended
        if not (origin[0] <= event.x < origin[0] + size[0]
                and origin[1] <= event.y < origin[1] + size[1]):
            return
        x, y = point(event)
        click = (min(x, width - 1), min(y, height - 1))
        if landmark is None:
            previous, box = session.frame, session.box
            if not session.advance():
                ended = True
                clear_check()
                check_message.set("End of video. Step back to check a pair of frames.")
            else:
                stabilizer = CameraStabilizer()
                stabilizer.update_frame_motion(previous)
                matrix, accepted = stabilizer.update_frame_motion(session.frame, box)
                landmark = click
                projected = matrix @ (*click, 1.0)
                prediction = tuple(projected[:2] / projected[2])
                check_message.set("Next frame: click the same background landmark.")
        else:
            observed = click
            checking = False
            canvas.configure(cursor="")
            raw = math.dist(landmark, observed)
            error = math.dist(prediction, observed)
            samples.append(error if accepted else None)
            valid = [sample for sample in samples if sample is not None]
            estimate = "Accepted" if accepted else "Rejected (identity fallback)"
            check_message.set(
                f"Frames {session.index} → {session.index + 1}: {estimate}   •   "
                f"Uncompensated {raw:.1f} px   •   Residual {error:.1f} px\n"
                f"Cyan cross = predicted   •   Magenta dot = marked   •   "
                f"Accepted checks {len(valid)}/{len(samples)}"
                + (f"   •   Median residual {np.median(valid):.1f} px" if valid else "")
            )
        draw()

    def cancel_selection():
        nonlocal selecting, candidate, start
        clear_check()
        selecting, candidate, start = False, None, None
        canvas.configure(cursor="")
        draw()

    def stop():
        pause()
        session.seed = session.box = None
        cancel_selection()

    def restart():
        nonlocal ended
        stop()
        session.restart()
        ended = False
        draw()

    def step(direction):
        nonlocal ended
        pause()
        cancel_selection()
        if direction > 0:
            ended = not session.advance()
        elif session.index > 0:
            session.seek(session.index - 1)
            ended = False
        draw()

    def select_box():
        nonlocal selecting, candidate, start
        pause()
        clear_check()
        selecting, candidate, start = True, None, None
        canvas.configure(cursor="crosshair")
        draw()

    def point(event):
        x = (event.x - origin[0]) * width / size[0]
        y = (event.y - origin[1]) * height / size[1]
        return min(width, max(0, round(x))), min(height, max(0, round(y)))

    def begin_box(event):
        nonlocal start, candidate
        if checking:
            mark_landmark(event)
        elif selecting:
            start = point(event)
            candidate = None
            draw()

    def drag_box(event):
        nonlocal candidate
        if selecting and start is not None:
            x, y = point(event)
            w, h = abs(x - start[0]), abs(y - start[1])
            candidate = BBox(min(x, start[0]), min(y, start[1]), w, h) if w and h else None
            draw()

    def confirm():
        if selecting and candidate:
            session.select(candidate)
            cancel_selection()
            resume()

    actions = [
        ("Play", resume), ("Pause", pause), ("Stop", stop), ("Restart", restart),
        ("Previous frame", lambda: step(-1)), ("Next frame", lambda: step(1)),
        ("Select bbox", select_box),
    ]
    for label, action in actions:
        ttk.Button(toolbar, text=label, command=action).pack(side="left", padx=2)
    confirm_button = ttk.Button(toolbar, text="Start tracking", command=confirm)
    confirm_button.pack(side="left", padx=2)
    ttk.Button(check_bar, text="Check stabilization", command=begin_check).pack(side="left")
    ttk.Label(check_bar, textvariable=check_message, padding=(8, 0)).pack(side="left")
    canvas.bind("<Configure>", draw)
    canvas.bind("<ButtonPress-1>", begin_box)
    canvas.bind("<B1-Motion>", drag_box)
    canvas.bind("<ButtonRelease-1>", drag_box)

    def shortcut(event):
        shortcuts = {
            "space": resume if timer is None else pause, "s": stop, "r": restart,
            "comma": lambda: step(-1), "period": lambda: step(1), "b": select_box,
            "Return": confirm, "c": cancel_selection, "q": root.destroy,
            "Escape": cancel_selection if selecting or checking else root.destroy,
        }
        action = shortcuts.get(event.keysym)
        if action:
            action()
            return "break"

    root.bind("<KeyPress>", shortcut)
    canvas.focus_set()
    root.mainloop()


def play(path: Path) -> None:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {path}")
        show_player(path, VideoSession(capture))
    finally:
        capture.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, help="Open this video instead of showing the file picker")
    args = parser.parse_args()
    path = args.video or choose_video()
    if path is not None:
        try:
            play(path)
        except (ValueError, OSError, cv2.error) as error:
            parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
